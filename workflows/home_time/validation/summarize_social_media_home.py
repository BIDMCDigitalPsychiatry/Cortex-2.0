import os
import re
import numpy as np
import pandas as pd

from validate_social_media_home import (
    REFERENCE_DIR,
    OUTPUT_DIR,
)

os.umask(0o077)

df = pd.read_csv(
    OUTPUT_DIR / "home_validation_all_n211_seed42.csv",
    dtype={"participant_id": str, "mindlamp_uid": str}
)

addresses = pd.read_csv(
    REFERENCE_DIR / "participant_addresses.csv",
    dtype={"participant_id": str}
)

alternative = pd.read_csv(
    REFERENCE_DIR /
    "alternative_addresses_geocoder_3.2.0_score_threshold_0.5.csv",
    dtype={"participant_id": str}
)

def normalize_address(value):

    if pd.isna(value):
        return ""

    return re.sub(
        r"[^a-z0-9]", "", str(value).lower()
    )

current = addresses["current_address"].map(
    normalize_address
)

mailing = addresses["home_address"].map(
    normalize_address
)

addresses["same_address"] = (
    current.eq(mailing)
    & current.ne("")
    & mailing.ne("")
)

df = df.merge(
    addresses[["participant_id", "same_address"]],
    on="participant_id",
    how="left",
    validate="one_to_one",
)

assert df["same_address"].notna().all()

alternative = alternative.rename(columns={
    "lat": "alt_latitude",
    "lon": "alt_longitude",
    "precision": "alt_precision",
})

df = df.merge(
    alternative[[
        "participant_id",
        "alt_latitude",
        "alt_longitude",
        "alt_precision"
    ]],
    on="participant_id",
    how="left",
    validate="one_to_one",
)

for column in [
    "inferred_latitude",
    "inferred_longitude",
    "alt_latitude",
    "alt_longitude",
]:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

def haversine_m(lat1, lon1, lat2, lon2):

    a, b, c, d = map(
        np.radians,
        [lat1, lon1, lat2, lon2]
    )

    z = (
        np.sin((c-a)/2)**2
        + np.cos(a)*np.cos(c)
        * np.sin((d-b)/2)**2
    )

    return (
        2 * 6371008.8
        * np.arcsin(np.sqrt(np.clip(z, 0, 1)))
    )

located = (
    np.isfinite(df["inferred_latitude"])
    & np.isfinite(df["inferred_longitude"])
)

range_precision = (
    df["geocoding_precision"].eq("range")
)

alt_valid = (
    np.isfinite(df["alt_latitude"])
    & np.isfinite(df["alt_longitude"])
)

concordant = (
    range_precision
    & df["same_address"]
)

dual_reference = (
    range_precision
    & ~df["same_address"]
    & alt_valid
    & df["alt_precision"].eq("range")
)

df["alternative_error_m"] = haversine_m(
    df["inferred_latitude"],
    df["inferred_longitude"],
    df["alt_latitude"],
    df["alt_longitude"]
)

df["nearest_reference_error_m"] = df[[
    "home_error_m",
    "alternative_error_m"
]].min(axis=1, skipna=False)

df["validation_cohort"] = np.select(
    [
        ~located,
        located & concordant,
        located & dual_reference,
    ],
    [
        "unidentified",
        "concordant_range",
        "dual_reference_range",
    ],
    default="remaining_located"
)

rows = []

def summarize(name, mask, column):

    errors = df.loc[
        mask & located, column
    ].dropna()

    n = len(errors)

    row = {
        "analysis": name,
        "eligible": int(mask.sum()),
        "located": int((mask & located).sum()),
        "n_errors": n,
        "median_m": errors.median(),
        "q1_m": errors.quantile(.25),
        "q3_m": errors.quantile(.75),
    }

    for radius in [50, 100, 200, 500]:

        count = int((errors <= radius).sum())

        row[f"within_{radius}m_n"] = count

        row[f"within_{radius}m_pct"] = (
            100 * count / n if n else np.nan
        )

    rows.append(row)

summarize(
    "All participants",
    pd.Series(True, index=df.index),
    "home_error_m"
)

summarize(
    "Current address - range",
    range_precision,
    "home_error_m"
)

summarize(
    "Concordant addresses - range",
    concordant,
    "home_error_m"
)

summarize(
    "Different addresses - current range",
    range_precision & ~df["same_address"],
    "home_error_m"
)

summarize(
    "Dual reference - current address",
    dual_reference,
    "home_error_m"
)

summarize(
    "Dual reference - mailing address",
    dual_reference,
    "alternative_error_m"
)

summarize(
    "Dual reference - nearest address",
    dual_reference,
    "nearest_reference_error_m"
)

summary = pd.DataFrame(rows)

print("\nFINAL ADDRESS AGREEMENT RESULTS")
print(summary.round(2).to_string(index=False))

print("\nFINAL COHORT DISTRIBUTION")
print(df["validation_cohort"].value_counts())

print("\nHOME STATUS")
print(df["home_status"].value_counts())

assert len(df) == 211
assert int(located.sum()) == 202

folder = OUTPUT_DIR / "address_agreement"
folder.mkdir(exist_ok=True, mode=0o700)

summary.to_csv(
    folder / "address_agreement_summary.csv",
    index=False
)

df[[
    "participant_id",
    "validation_cohort",
    "same_address",
    "geocoding_precision",
    "alt_precision",
    "home_status",
    "home_confidence",
    "home_error_m",
    "alternative_error_m",
    "nearest_reference_error_m"
]].to_csv(
    folder / "participant_validation_cohorts.csv",
    index=False
)

print("\nSaved to:", folder)
