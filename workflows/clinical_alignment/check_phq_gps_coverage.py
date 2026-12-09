from pathlib import Path
import pandas as pd

base = Path.home() / "dropbox_ali/Digital Clinic/hometime_phq_gad"

clinical = pd.read_csv(base / "phq_gad_totals.csv")
daily = pd.read_csv(base / "hometime_daily.csv")

clinical = clinical[clinical["scale"].eq("PHQ-9")].copy()
clinical["datetime"] = pd.to_datetime(
    clinical["datetime"], utc=True, errors="coerce"
)
clinical["total"] = pd.to_numeric(
    clinical["total"], errors="coerce"
)
clinical = clinical.dropna(subset=["pid", "datetime", "total"])

daily["local_date"] = pd.to_datetime(
    daily["local_date"], errors="coerce"
).dt.date
daily["coverage_frac"] = pd.to_numeric(
    daily["coverage_frac"], errors="coerce"
)
daily = daily.dropna(
    subset=["uid", "pid", "local_date", "coverage_frac"]
)

# Temporary DST adjustment for approximate feasibility analysis.
# Original data are preserved.
assert daily["coverage_frac"].ge(0).all()
n_dst = (daily["coverage_frac"] > 1).sum()
daily["coverage_frac"] = daily["coverage_frac"].clip(upper=1)

assert not daily.duplicated(["uid", "local_date"]).any()

crosswalk = daily[["uid", "pid"]].drop_duplicates()
clinical = clinical.merge(crosswalk, on="pid", how="inner")

coverage = {
    (r.uid, r.local_date): float(r.coverage_frac)
    for r in daily.itertuples(index=False)
}

records = []

for r in clinical.itertuples(index=False):
    end = r.datetime
    start = end - pd.Timedelta(days=7)

    observed_hours = 0.0
    available_hours = 0.0
    days_present = 0

    day = start.floor("D")

    while day < end:
        next_day = day + pd.Timedelta(days=1)
        overlap_start = max(start, day)
        overlap_end = min(end, next_day)
        hours = (overlap_end - overlap_start).total_seconds() / 3600

        if hours > 0:
            fraction = coverage.get((r.uid, day.date()))
            if fraction is not None:
                observed_hours += hours * fraction
                available_hours += hours
                days_present += 1

        day = next_day

    records.append({
        "pid": r.pid,
        "uid": r.uid,
        "assessment": end,
        "phq9": r.total,
        "days_present": days_present,
        "available_hours": available_hours,
        "estimated_observed_hours": observed_hours,
        "estimated_coverage_pct": 100 * observed_hours / 168,
    })

result = pd.DataFrame(records)

print("\n" + "=" * 65)
print("PHQ-9 CLINICAL WINDOW COVERAGE")
print("=" * 65)

print("DST values temporarily capped:", n_dst)
print("PHQ-9 windows:", len(result))
print("Participants:", result["uid"].nunique())

print("\nDAILY RECORDS PER WINDOW")
print(result["days_present"].value_counts().sort_index().to_string())

print("\nESTIMATED OBSERVED GPS HOURS")
print(result["estimated_observed_hours"].describe(
    percentiles=[.1, .25, .5, .75, .9]
).round(2).to_string())

print("\nESTIMATED GPS COVERAGE (%)")
print(result["estimated_coverage_pct"].describe(
    percentiles=[.1, .25, .5, .75, .9]
).round(2).to_string())

complete = result[result["available_hours"] >= 168 - 1e-6]

print("\nWINDOWS WITH ALL CALENDAR DAYS REPRESENTED")
print("Windows:", len(complete))
print("Participants:", complete["uid"].nunique())

print("\nREPEATED PHQ-9 WINDOWS PER PARTICIPANT")
counts = result.groupby("uid").size()
print("At least 2:", (counts >= 2).sum())
print("At least 3:", (counts >= 3).sum())

print("\nREPEATED WINDOWS WITH ALL CALENDAR DAYS REPRESENTED")
counts_complete = complete.groupby("uid").size()
print("At least 2:", (counts_complete >= 2).sum())
print("At least 3:", (counts_complete >= 3).sum())

result["severity"] = pd.cut(
    result["phq9"],
    bins=[-1, 4, 9, 14, 19, 27],
    labels=[
        "Minimal", "Mild", "Moderate",
        "Moderately severe", "Severe"
    ]
)

print("\nPHQ-9 SEVERITY AND ESTIMATED COVERAGE")
print(result.groupby("severity", observed=True).agg(
    windows=("uid", "size"),
    participants=("uid", "nunique"),
    median_coverage_pct=("estimated_coverage_pct", "median"),
    median_days_present=("days_present", "median"),
).round(2).to_string())


print("\n" + "=" * 65)
print("WITHIN-PERSON PHQ-9 VS GPS COVERAGE")
print("=" * 65)

import statsmodels.formula.api as smf

analysis = complete.copy()
analysis["study_day"] = (
    analysis["assessment"]
    - analysis.groupby("uid")["assessment"].transform("min")
).dt.total_seconds() / 86400

# Remove participants with only one usable assessment.
counts = analysis.groupby("uid")["uid"].transform("size")
analysis = analysis[counts >= 2].copy()

# Remove participants with no within-person PHQ-9 variation.
variation = analysis.groupby("uid")["phq9"].transform("nunique")
analysis = analysis[variation >= 2].copy()

print("Participants:", analysis["uid"].nunique())
print("PHQ-9 windows:", len(analysis))

if analysis["uid"].nunique() >= 2:
    model = smf.ols(
        "estimated_coverage_pct ~ phq9 + study_day + C(uid)",
        data=analysis
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": analysis["uid"]}
    )

    coef = model.params["phq9"]
    ci = model.conf_int().loc["phq9"]
    pvalue = model.pvalues["phq9"]

    print("\nChange in GPS coverage per 1-point higher PHQ-9:")
    print(f"Coefficient: {coef:.3f} percentage points")
    print(f"95% CI: [{ci.iloc[0]:.3f}, {ci.iloc[1]:.3f}]")
    print(f"p-value: {pvalue:.4g}")
else:
    print("Insufficient participants for regression.")

print("\nNOTE: Coverage is approximate. UTC clinical dates are")
print("compared with local GPS calendar dates, and daily coverage")
print("is prorated uniformly. These are not exact supported hours.")
