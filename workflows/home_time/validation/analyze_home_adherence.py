from pathlib import Path
import os

import numpy as np
import pandas as pd

os.umask(0o077)

ROOT = Path.home() / "Research/degauss_social_media/validation_50m"
ACTIVE = Path.home() / "dropbox_ali/Social Media Phase 2/active"
OUT = ROOT / "clinical_comparison"
OUT.mkdir(exist_ok=True, parents=True)

home = pd.read_csv(
    ROOT / "home_validation_all_n211_seed42.csv",
    dtype={"participant_id": str, "mindlamp_uid": str}
)

cohort = pd.read_csv(
    ROOT / "address_disagreement/primary_cohort_geocoding_quality.csv",
    dtype={"participant_id": str}
)

clinical = pd.read_csv(
    ACTIVE / "survey_scores_wide.csv",
    dtype={"participant_id": str}
)

df = cohort[["participant_id"]].merge(
    home,
    on="participant_id",
    validate="one_to_one"
).merge(
    clinical,
    on="participant_id",
    how="left",
    validate="one_to_one"
)

df["group"] = np.where(
    df["home_status"].eq("low_home_confidence"),
    "Unidentified",
    "Identified"
)

assert len(df) == 180
assert df["group"].eq("Unidentified").sum() == 9

df = df.sort_values("mindlamp_uid").reset_index(drop=True)

df["case"] = ""

mask = df["group"].eq("Unidentified")

df.loc[mask, "case"] = [
    f"P{i+1:02d}" for i in range(9)
]

# Weekly questionnaire completion

for measure in ["phq9", "gad7", "isi", "ucla"]:

    cols = [f"{measure}_w{i}" for i in range(6)]

    df[f"{measure}_completed"] = (
        df[cols].notna().sum(axis=1)
    )

    df[f"{measure}_adherence_pct"] = (
        df[f"{measure}_completed"] / 6 * 100
    )

# Daily EMA availability and completed days

ema_files = {
    p.stem.removeprefix("daily_survey_"): p
    for p in (ACTIVE / "daily_survey").glob(
        "daily_survey_U*.csv"
    )
}

rows = []

for r in df.itertuples(index=False):

    p = ema_files.get(r.mindlamp_uid)

    row = {
        "participant_id": r.participant_id,
        "ema_file_available": p is not None,
        "ema_recorded_days": np.nan,
        "ema_completed_days": np.nan,
        "ema_complete_all_three_days": np.nan
    }

    if p is not None:

        ema = pd.read_csv(
            p,
            usecols=[
                "date",
                "score_dep",
                "score_anx",
                "score_fxn"
            ]
        )

        ema["date"] = pd.to_datetime(
            ema["date"], errors="coerce"
        ).dt.normalize()

        measures = [
            "score_dep",
            "score_anx",
            "score_fxn"
        ]

        ema[measures] = ema[measures].apply(
            pd.to_numeric, errors="coerce"
        )

        ema = ema.groupby("date")[measures].mean()

        row["ema_recorded_days"] = len(ema)

        row["ema_completed_days"] = int(
            ema.notna().any(axis=1).sum()
        )

        row["ema_complete_all_three_days"] = int(
            ema.notna().all(axis=1).sum()
        )

    rows.append(row)

df = df.merge(
    pd.DataFrame(rows),
    on="participant_id",
    validate="one_to_one"
)

# Group comparison

metrics = [
    "ema_file_available",
    "ema_recorded_days",
    "ema_completed_days",
    "ema_complete_all_three_days",
    "phq9_adherence_pct",
    "gad7_adherence_pct",
    "isi_adherence_pct",
    "ucla_adherence_pct"
]

summary = []

for metric in metrics:

    a = df.loc[
        df["group"].eq("Identified"), metric
    ].dropna()

    b = df.loc[
        df["group"].eq("Unidentified"), metric
    ].dropna()

    summary.append({
        "metric": metric,
        "identified_n": len(a),
        "unidentified_n": len(b),
        "identified_mean": a.mean(),
        "unidentified_mean": b.mean(),
        "identified_median": a.median(),
        "unidentified_median": b.median()
    })

summary = pd.DataFrame(summary)

print("\nADHERENCE GROUP COMPARISON")
print("=" * 100)
print(summary.round(2).to_string(index=False))

print("\nDAILY EMA FILE AVAILABILITY")
print(pd.crosstab(
    df["group"],
    df["ema_file_available"]
))

individual = df.loc[
    df["group"].eq("Unidentified"),
    ["case"] + metrics
]

print("\nINDIVIDUAL ADHERENCE")
print("=" * 100)
print(individual.round(2).to_string(index=False))

summary.to_csv(
    OUT / "adherence_group_summary.csv",
    index=False
)

individual.to_csv(
    OUT / "individual_adherence.csv",
    index=False
)

print("\nResults saved.")
