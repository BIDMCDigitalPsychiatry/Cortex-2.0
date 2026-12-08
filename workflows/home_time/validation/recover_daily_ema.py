from pathlib import Path
import ast
import json
import os

import numpy as np
import pandas as pd

os.umask(0o077)

ROOT = Path.home() / "Research/degauss_social_media/validation_50m"
ACTIVE = Path.home() / "dropbox_ali/Social Media Phase 2/active"

OUT = ROOT / "clinical_comparison"
RECOVERED = OUT / "recovered_daily_ema"
RECOVERED.mkdir(parents=True, exist_ok=True)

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

MEASURES = ["score_anx", "score_fxn", "score_dep"]

def parse(raw):
    try:
        items = json.loads(raw)
    except (ValueError, TypeError):
        items = ast.literal_eval(raw)

    result = {}

    for item in items:

        question = str(item["item"]).lower().strip()

        value = pd.to_numeric(
            item["value"],
            errors="coerce"
        )

        if "rate my anxiety today" in question:
            result["score_anx"] = value

        elif "manage my day-to-day life" in question:
            result["score_fxn"] = value

        elif "rate your mood today" in question:
            result["score_dep"] = value

    return result

rows = []
checks = []

for i, r in enumerate(df.itertuples(index=False), 1):

    raw = ACTIVE / "survey" / f"survey_{r.mindlamp_uid}.csv"

    row = {
        "group": r.group,
        "case": r.case,
        "raw_available": raw.exists(),
        "daily_submissions": np.nan,
        "response_days": np.nan,
        "complete_days": np.nan,
        "parse_errors": np.nan
    }

    if not raw.exists():
        rows.append(row)
        continue

    surveys = pd.read_csv(
        raw,
        usecols=["activity", "timestamp", "temporal_slices"]
    )

    daily = surveys[
        surveys["activity"].eq(ACTIVITY)
    ]

    records = []
    failed = 0

    for s in daily.itertuples(index=False):

        try:
            scores = parse(s.temporal_slices)

            date = pd.to_datetime(
                float(s.timestamp),
                unit="ms",
                utc=True
            ).tz_convert(r.timezone).date()

            records.append({
                "date": date,
                **scores
            })

        except (ValueError, TypeError, SyntaxError, KeyError):
            failed += 1

    recovered = pd.DataFrame(records).reindex(
        columns=["date", *MEASURES]
    )

    recovered["date"] = pd.to_datetime(
        recovered["date"]
    )

    recovered = (
        recovered.groupby("date", as_index=False)
        [MEASURES].mean()
    )

    row["daily_submissions"] = len(daily)
    row["response_days"] = len(recovered)

    row["complete_days"] = int(
        recovered[MEASURES].notna().all(axis=1).sum()
    )

    row["parse_errors"] = failed

    rows.append(row)

    if r.group == "Unidentified":

        recovered.to_csv(
            RECOVERED / f"{r.case}_daily.csv",
            index=False
        )

        existing = (
            ACTIVE / "daily_survey"
            / f"daily_survey_{r.mindlamp_uid}.csv"
        )

        if existing.exists():

            old = pd.read_csv(existing)

            old["date"] = pd.to_datetime(
                old["date"], errors="coerce"
            ).dt.normalize()

            old[MEASURES] = old[MEASURES].apply(
                pd.to_numeric, errors="coerce"
            )

            old = old.groupby(
                "date", as_index=False
            )[MEASURES].mean()

            paired = recovered.merge(
                old,
                on="date",
                suffixes=("_new", "_old")
            )

            for m in MEASURES:

                a = paired[f"{m}_new"]
                b = paired[f"{m}_old"]

                valid = a.notna() & b.notna()

                checks.append({
                    "case": r.case,
                    "measure": m,
                    "matched_days": int(valid.sum()),
                    "recovered_days": len(recovered),
                    "existing_days": len(old),
                    "score_agreement_pct": (
                        100 * np.isclose(
                            a[valid], b[valid]
                        ).mean()
                        if valid.any() else np.nan
                    )
                })

    if i % 20 == 0 or i == len(df):
        print(f"Processed {i}/{len(df)}", flush=True)

results = pd.DataFrame(rows)

print("\nRECOVERED SCORE VALIDATION")
print("=" * 90)

print(
    pd.DataFrame(checks)
    .round(2)
    .to_string(index=False)
)

print("\nDAILY EMA PARTICIPATION")
print("=" * 90)

for group, g in results.groupby("group"):

    print("\nGroup:", group)
    print("Participants:", len(g))
    print("Original survey files:", g["raw_available"].sum())

    print(g[[
        "daily_submissions",
        "response_days",
        "complete_days",
        "parse_errors"
    ]].agg(["count", "mean", "median", "min", "max"])
      .round(2).to_string())

print("\nINDIVIDUAL RESULTS")
print("=" * 90)

print(
    results[results["group"].eq("Unidentified")]
    .round(2)
    .to_string(index=False)
)

results.to_csv(
    OUT / "actual_daily_ema_participation.csv",
    index=False
)

pd.DataFrame(checks).to_csv(
    OUT / "recovered_ema_score_validation.csv",
    index=False
)

print("\nResults saved.")
