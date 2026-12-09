import os
import numpy as np
import pandas as pd
from timezonefinder import TimezoneFinder

from validate_social_media_home import (
    REFERENCE_DIR,
    OUTPUT_DIR,
    MAX_GAP_MS,
    index_gps_files,
    load_gps,
    get_timezone,
)

from validate_extrasensory_home import (
    build_participant_places,
    infer_home,
    haversine_m,
)

os.umask(0o077)

HOUR = 3600000
SEED = 42
RADIUS_M = 500


def distances(lat, lon, ref_lat, ref_lon):

    a, b, c, d = map(
        np.radians,
        [lat, lon, ref_lat, ref_lon]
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


def normalize(s):

    return (
        s.fillna("")
        .str.lower()
        .str.replace(r"[^a-z0-9]", "", regex=True)
    )


def dominant_half(seq):

    if not seq:
        return None

    sums = (
        pd.concat(seq)
        .groupby(level=0)
        .sum()
        .sort_index()
    )

    if len(sums) and sums.sum() > 0:
        return int(sums.idxmax())

    return None


def main():

    df = pd.read_csv(
        OUTPUT_DIR / "home_validation_all_n211_seed42.csv",
        dtype={
            "participant_id": str,
            "mindlamp_uid": str
        }
    )

    cases = pd.read_csv(
        OUTPUT_DIR / "address_disagreement/primary_13_cases.csv",
        dtype={"participant_id": str}
    )

    cases = cases[cases["closest_distance"] <= 10000]

    selected = df.merge(
        cases[["participant_id", "case", "closest_distance"]],
        on="participant_id",
        validate="one_to_one"
    ).sort_values("case")

    assert len(selected) == 6

    print("Participants:", len(selected), flush=True)

    index = index_gps_files()
    tf = TimezoneFinder()

    folder = OUTPUT_DIR / "primary_remaining6_diagnostics"
    folder.mkdir(mode=0o700, exist_ok=True)

    summaries = []

    for i, r in enumerate(
        selected.itertuples(index=False), 1
    ):

        print(
            f"\n[{i}/{len(selected)}] Processing {r.case}",
            flush=True
        )

        try:

            fixes = load_gps(index[r.mindlamp_uid])
            tz = get_timezone(fixes, tf)

            if tz is None:
                raise ValueError("Unknown timezone")

            clean, a, p, supported = build_participant_places(
                fixes,
                tz,
                MAX_GAP_MS
            )

            h = infer_home(
                clean,
                a,
                p,
                supported,
                tz,
                MAX_GAP_MS
            )

            home = int(h["home_place_candidate_id"])

            a = a[[
                "episode_start_ms",
                "episode_end_ms",
                "place_candidate_id"
            ]].apply(
                pd.to_numeric,
                errors="coerce"
            ).dropna()

            a = a[
                a["episode_end_ms"]
                > a["episode_start_ms"]
            ]

            starts = a["episode_start_ms"].to_numpy(float)
            ends = a["episode_end_ms"].to_numpy(float)
            ids = a["place_candidate_id"].to_numpy(int)

            lookup = p.set_index(
                "place_candidate_id"
            )[[
                "representative_latitude",
                "representative_longitude"
            ]]

            near = distances(
                lookup["representative_latitude"],
                lookup["representative_longitude"],
                r.reference_home_latitude,
                r.reference_home_longitude
            ) <= RADIUS_M

            near_ids = set(lookup.index[near])

            first = pd.to_datetime(
                starts.min(),
                unit="ms",
                utc=True
            ).tz_convert(tz).date()

            last = pd.to_datetime(
                ends.max(),
                unit="ms",
                utc=True
            ).tz_convert(tz).date()

            dates = pd.date_range(
                first,
                last,
                freq="D"
            )

            nights = []
            totals = []

            for day in dates:

                lo = pd.Timestamp(
                    f"{day.date()} 00:00:00"
                ).tz_localize(tz).timestamp() * 1000

                hi = pd.Timestamp(
                    f"{day.date()} 06:00:00"
                ).tz_localize(tz).timestamp() * 1000

                overlap = np.maximum(
                    0,
                    np.minimum(ends, hi)
                    - np.maximum(starts, lo)
                )

                sums = pd.Series(
                    overlap[overlap > 0],
                    index=ids[overlap > 0]
                ).groupby(level=0).sum()

                observed = float(sums.sum())

                totals.append(sums)

                dominant = (
                    int(sums.sort_index().idxmax())
                    if observed > 0
                    else None
                )

                nights.append({
                    "night": len(nights) + 1,
                    "possible_hours": (hi-lo)/HOUR,
                    "assigned_hours": observed/HOUR,
                    "home_hours": (
                        float(sums.get(home, 0))/HOUR
                    ),
                    "near_reference_hours": (
                        float(
                            sums[
                                sums.index.isin(near_ids)
                            ].sum()
                        )/HOUR
                    ),
                    "home_dominant": (
                        int(dominant == home)
                        if observed > 0
                        else np.nan
                    ),
                    "dominant_place": dominant
                })

            n = pd.DataFrame(nights)

            obs = n[n["assigned_hours"] > 0]

            mid = len(totals) // 2

            f = dominant_half(totals[:mid])
            l = dominant_half(totals[mid:])

            shift = (
                np.nan
                if f is None or l is None
                else haversine_m(
                    *lookup.loc[f],
                    *lookup.loc[l]
                )
            )

            d = distances(
                clean["latitude"],
                clean["longitude"],
                r.reference_home_latitude,
                r.reference_home_longitude
            )

            hour = pd.to_datetime(
                clean["timestamp"],
                unit="ms",
                utc=True
            ).dt.tz_convert(tz).dt.hour

            q = (d <= RADIUS_M) & (hour < 6)

            row = {
                "case": r.case,

                "error_km":
                    r.closest_distance / 1000,

                "span_nights":
                    len(n),

                "observed_nights":
                    len(obs),

                "assigned_hours":
                    n["assigned_hours"].sum(),

                "assigned_coverage_pct":
                    100 * n["assigned_hours"].sum()
                    / n["possible_hours"].sum(),

                "median_observed_night_hours":
                    obs["assigned_hours"].median(),

                "nights_ge_1h":
                    int(
                        (n["assigned_hours"] >= 1).sum()
                    ),

                "nights_ge_3h":
                    int(
                        (n["assigned_hours"] >= 3).sum()
                    ),

                "home_dominant_nights_pct":
                    100 * obs["home_dominant"].mean(),

                "home_dominant_ge_3h_pct":
                    100 * n.loc[
                        n["assigned_hours"] >= 3,
                        "home_dominant"
                    ].mean(),

                "home_occupancy_pct":
                    100 * n["home_hours"].sum()
                    / n["assigned_hours"].sum(),

                "reference_occupancy_pct":
                    100 * n["near_reference_hours"].sum()
                    / n["assigned_hours"].sum(),

                "reference_near_clean_fixes_all":
                    int((d <= RADIUS_M).sum()),

                "reference_near_clean_fixes_night":
                    int(q.sum()),

                "half_shift_m":
                    shift,

                "reproduced_home_distance_m":
                    haversine_m(
                        h["inferred_latitude"],
                        h["inferred_longitude"],
                        r.inferred_latitude,
                        r.inferred_longitude
                    ),

                "saved_confidence_pct":
                    100 * r.home_confidence
            }

            n.to_csv(
                folder / f"{r.case}_nightly.csv",
                index=False
            )

            summaries.append(row)

            pd.DataFrame(summaries).to_csv(
                folder / "summary.csv",
                index=False
            )

            print(
                pd.Series(row).to_string(),
                flush=True
            )

        except Exception as exc:

            print(
                "Diagnostic error:",
                type(exc).__name__,
                flush=True
            )

            raise

    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)

    print(
        pd.DataFrame(summaries)
        .round(2)
        .to_string(index=False)
    )

    print("\nResults saved in:", folder)


if __name__ == "__main__":
    main()
