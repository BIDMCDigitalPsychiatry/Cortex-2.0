from pathlib import Path
import sys
import hashlib
import argparse

import numpy as np
import pandas as pd

sys.path.insert(
    0, str(Path("workflows/clinical_alignment").resolve())
)

from run_phq_distance_pilot import (
    candidates, gps, make_donors, DAY_MS
)
from cortex2_engine.features.gps_gap_imputation import (
    ImputationConfig, impute_timelines, _haversine
)
from cortex2_engine.features.gps_pipeline_qc import GPSQCConfig

OUT = Path(
    "outputs/clinical_alignment/phq_multigap_longitudinal_partial.csv"
)

MAX_SPEED = GPSQCConfig().max_speed_kmh


def distance_m(frame):
    """Raw distance on observed, temporally supported GPS edges."""
    frame = frame.sort_values("timestamp")
    t = frame.timestamp.to_numpy(np.int64)
    xy = frame[["latitude", "longitude"]].to_numpy(float)

    if len(t) < 2:
        return 0.0

    dt = np.diff(t) / 1000.0
    d = _haversine(
        xy[:-1, 0], xy[:-1, 1],
        xy[1:, 0], xy[1:, 1]
    )

    speed = np.divide(
        d * 3.6, dt,
        out=np.full_like(d, np.inf, dtype=float),
        where=dt > 0
    )

    valid = (
        np.isfinite(d)
        & (dt > 0)
        & (dt <= 60)
        & (speed <= MAX_SPEED)
    )

    return float(d[valid].sum())


def select_gaps(fixes, target_fraction=0.10, max_gaps=8):
    """Select nonoverlapping moving intervals across the week."""
    fixes = fixes.sort_values("timestamp").reset_index(drop=True)
    t = fixes.timestamp.to_numpy(np.int64)
    xy = fixes[["latitude", "longitude"]].to_numpy(float)

    original_m = distance_m(fixes)
    if original_m <= 0:
        return None

    options = []

    # Scan two-minute moving intervals.
    for i in range(8, len(t) - 12, 20):
        j = int(np.searchsorted(t, t[i] + 120_000))

        if j >= len(t) - 8 or j <= i + 8:
            continue

        duration = t[j] - t[i]
        if not 90_000 <= duration <= 150_000:
            continue

        if np.diff(t[i:j + 1]).max() > 60_000:
            continue

        portion = fixes.iloc[i:j + 1]
        movement = distance_m(portion)

        if movement <= 0:
            continue

        accuracy = pd.to_numeric(
            portion.iloc[[0, -1]].accuracy,
            errors="coerce"
        ).to_numpy(float)

        if not np.isfinite(accuracy).all():
            continue

        endpoint = float(_haversine(
            xy[i, 0], xy[i, 1],
            xy[j, 0], xy[j, 1]
        ))

        if endpoint <= 2 * accuracy.sum():
            continue

        if endpoint * 3600000 / duration > MAX_SPEED * 1000:
            continue

        options.append((movement, i, j))

    if not options:
        return None

    # Prioritize measurable movement, avoiding overlap.
    options.sort(reverse=True)

    selected = []
    removed_m = 0.0

    for movement, i, j in options:
        if any(i <= b and j >= a for _, a, b in selected):
            continue

        selected.append((movement, i, j))
        removed_m += movement

        if (
            removed_m >= target_fraction * original_m
            or len(selected) >= max_gaps
        ):
            break

    selected.sort(key=lambda x: x[1])

    keep = np.ones(len(fixes), dtype=bool)
    gaps = []

    for movement, i, j in selected:
        keep[i + 1:j] = False
        gaps.append({
            "start_ms": int(t[i]),
            "end_ms": int(t[j]),
            "reference_m": movement,
            "removed_points": int(j - i - 1)
        })

    return (
        fixes.loc[keep].reset_index(drop=True),
        gaps,
        original_m,
        removed_m
    )


def recover_gap(timeline, gap):
    """Recover one masked interval, requiring complete support."""
    t0, t1 = gap["start_ms"], gap["end_ms"]

    part = timeline.loc[
        timeline.timestamp.between(t0, t1)
    ].sort_values("timestamp")

    if len(part) < 3 or "imputed" not in part:
        return np.nan

    times = part.timestamp.to_numpy(np.int64)

    if times[0] != t0 or times[-1] != t1:
        return np.nan

    if not part.imputed.fillna(False).any():
        return np.nan

    if np.diff(times).max() > 60000:
        return np.nan

    # Reject any implausibly fast reconstructed edge.
    xy = part[["latitude", "longitude"]].to_numpy(float)
    d = _haversine(
        xy[:-1, 0], xy[:-1, 1],
        xy[1:, 0], xy[1:, 1]
    )
    dt = np.diff(times) / 1000.0

    if (
        not np.isfinite(d).all()
        or (dt <= 0).any()
        or ((d * 3.6 / dt) > MAX_SPEED).any()
    ):
        return np.nan

    return float(d.sum())



def run_case(r, args):
    end = int(r.assessment.timestamp() * 1000)
    start = end - 7 * DAY_MS

    fixes = gps(r.uid, start, end)

    if not 100 <= len(fixes) <= args.max_points:
        return None

    selected = select_gaps(
        fixes,
        target_fraction=args.fraction,
        max_gaps=args.max_gaps
    )

    if selected is None:
        return None

    masked, gaps, original_m, removed_m = selected
    masked_m = distance_m(masked)

    seed = int(hashlib.sha256(
        f"{r.uid}:{end}".encode()
    ).hexdigest()[:8], 16)

    donors = make_donors(
        gps(r.uid, start - 14 * DAY_MS, start - 1)
    )

    cfg = ImputationConfig(m=args.draws, seed=seed)

    timelines, _ = impute_timelines(
        masked,
        donors,
        config=cfg,
        window_start_ms=start,
        window_end_ms=end
    )

    # Evaluate each deliberately masked gap independently.
    estimates = []

    for gap in gaps:
        draws = [
            recover_gap(timeline, gap)
            for timeline in timelines
        ]

        # A gap is usable only when all imputation draws
        # reconstruct it successfully.
        if draws and np.isfinite(draws).all():
            estimates.append(float(np.mean(draws)))
        else:
            estimates.append(np.nan)

    references = np.array(
        [g["reference_m"] for g in gaps],
        dtype=float
    )
    estimates = np.array(estimates, dtype=float)

    recovered = np.isfinite(estimates)

    n_recovered = int(recovered.sum())
    n_total = len(gaps)

    reference_recovered_m = float(
        references[recovered].sum()
    )
    estimated_recovered_m = float(
        estimates[recovered].sum()
    )

    unresolved_reference_m = float(
        references[~recovered].sum()
    )

    complete = n_recovered == n_total and n_total > 0

    # Only produce a complete reconstructed distance
    # if every deliberately masked gap was recovered.
    reconstructed_m = (
        masked_m + estimated_recovered_m
        if complete else np.nan
    )

    return {
        "uid": r.uid,
        "assessment": r.assessment.isoformat(),
        "phq9": float(r.phq9),

        "original_distance_km": original_m / 1000,
        "masked_distance_km": masked_m / 1000,
        "reconstructed_distance_km": reconstructed_m / 1000,

        "n_masked_gaps": n_total,
        "n_recovered_gaps": n_recovered,
        "n_unresolved_gaps": n_total - n_recovered,

        "removed_reference_km": removed_m / 1000,
        "recovered_reference_km": reference_recovered_m / 1000,
        "recovered_estimate_km": estimated_recovered_m / 1000,
        "unresolved_reference_km": unresolved_reference_m / 1000,

        "gap_recovery_fraction": n_recovered / n_total,
        "distance_recovery_fraction": (
            reference_recovered_m / removed_m
            if removed_m > 0 else np.nan
        ),

        "recovered_gap_absolute_error_km": (
            abs(estimated_recovered_m - reference_recovered_m) / 1000
            if n_recovered else np.nan
        ),

        "removed_points": sum(
            g["removed_points"] for g in gaps
        ),
        "target_fraction": args.fraction,
        "actual_removed_fraction": removed_m / original_m,

        "complete_draws": (
            len(timelines) if complete else 0
        ),
        "total_draws": len(timelines),
        "reconstruction_complete": complete,

        "reconstruction_error_km": (
            reconstructed_m / 1000 - original_m / 1000
            if complete else np.nan
        )
    }


def within_person_association(df, column):
    """Participant-centered association using log(1 + distance)."""
    x = np.log1p(pd.to_numeric(df[column], errors="coerce"))
    y = pd.to_numeric(df["phq9"], errors="coerce")

    work = df[["uid"]].copy()
    work["x"] = x
    work["y"] = y
    work = work.dropna()

    work["x"] -= work.groupby("uid")["x"].transform("mean")
    work["y"] -= work.groupby("uid")["y"].transform("mean")

    denom = np.sqrt(
        (work.x ** 2).sum() * (work.y ** 2).sum()
    )
    if denom == 0:
        return np.nan

    return float((work.x * work.y).sum() / denom)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--participants", type=int, default=30)
    parser.add_argument("--windows-per-participant", type=int, default=3)
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--fraction", type=float, default=0.10)
    parser.add_argument("--max-gaps", type=int, default=8)
    parser.add_argument("--max-points", type=int, default=150000)
    args = parser.parse_args()

    if (
        args.participants < 1
        or args.windows_per_participant < 2
        or args.draws < 1
        or args.max_gaps < 1
        or not 0 < args.fraction < 1
    ):
        parser.error("Invalid arguments")

    assessments = candidates().copy()
    assessments["assessment"] = pd.to_datetime(
        assessments["assessment"], utc=True
    )
    assessments = assessments.dropna(
        subset=["uid", "assessment", "phq9"]
    )
    assessments = assessments.drop_duplicates(
        ["uid", "assessment"]
    ).sort_values(["uid", "assessment"])

    available = assessments.groupby("uid").size()
    eligible_ids = set(available[available >= 2].index)

    print("Participants with repeated PHQ-9 assessments:",
          len(eligible_ids), flush=True)

    if not eligible_ids:
        print("No repeated assessments in candidate source.")
        return

    rows = []
    enrolled = 0

    for uid, group in assessments.groupby("uid", sort=False):
        if uid not in eligible_ids:
            continue

        participant_rows = []

        for r in group.itertuples(index=False):
            if len(participant_rows) >= args.windows_per_participant:
                break

            try:
                result = run_case(r, args)
            except Exception as exc:
                print(
                    f"SKIP {uid}: {type(exc).__name__}: {exc}",
                    flush=True
                )
                continue

            if result is not None:
                participant_rows.append(result)

        if len(participant_rows) < 2:
            continue

        rows.extend(participant_rows)
        enrolled += 1

        pd.DataFrame(rows).to_csv(OUT, index=False)

        print(
            f"{uid} | windows={len(participant_rows)}"
            f" | reconstructed="
            f"{sum(x['reconstruction_complete'] for x in participant_rows)}",
            flush=True
        )

        if enrolled >= args.participants:
            break

    print("\n=== LONGITUDINAL CLINICAL MASKING ===")

    if not rows:
        print("No participants with at least two eligible windows.")
        return

    df = pd.DataFrame(rows)

    print("Participants:", df.uid.nunique())
    print("PHQ-9 windows:", len(df))
    print("Fully reconstructed windows:",
          int(df.reconstruction_complete.sum()))

    print("\\nPARTIAL RECONSTRUCTION")
    print("Total masked gaps:", int(df.n_masked_gaps.sum()))
    print("Recovered gaps:", int(df.n_recovered_gaps.sum()))
    print("Unresolved gaps:", int(df.n_unresolved_gaps.sum()))

    print(
        "Windows with at least one recovered gap:",
        int((df.n_recovered_gaps > 0).sum())
    )

    print(
        "Windows with partial reconstruction:",
        int(
            ((df.n_recovered_gaps > 0)
             & (df.n_unresolved_gaps > 0)).sum()
        )
    )

    total_removed = df.removed_reference_km.sum()
    recovered_reference = df.recovered_reference_km.sum()

    print(
        "Removed reference distance (km):",
        round(total_removed, 2)
    )
    print(
        "Reference distance in recovered gaps (km):",
        round(recovered_reference, 2)
    )
    print(
        "Estimated distance in recovered gaps (km):",
        round(df.recovered_estimate_km.sum(), 2)
    )
    print(
        "Fraction of removed distance covered by successful gaps:",
        f"{recovered_reference / total_removed:.1%}"
        if total_removed > 0 else "N/A"
    )

    valid = df[df.n_recovered_gaps > 0]

    if len(valid):
        print(
            "Median absolute recovery error per window (km):",
            round(
                valid.recovered_gap_absolute_error_km.median(), 3
            )
        )

    print(
        "NOTE: Partial recovery is evaluated only on recovered gaps."
    )
    print(
        "Incomplete weeks are NOT treated as complete distances."
    )

    print("Median movement removed:",
          f"{df.actual_removed_fraction.median():.1%}")

    print("\nWITHIN-PERSON ASSOCIATIONS")
    print("Distance vs PHQ-9; participant-centered correlation")

    # Original and masked conditions on all available windows.
    for label, col in (
        ("Original (all)", "original_distance_km"),
        ("Masked (all)", "masked_distance_km")
    ):
        value = within_person_association(df, col)
        print(f"{label}: {value:.3f}")

    # Use identical assessment windows for the three-way comparison.
    paired = df.loc[
        df.reconstruction_complete
        & df.reconstructed_distance_km.notna()
    ].copy()

    counts = paired.groupby("uid").size()
    paired = paired[
        paired.uid.isin(counts[counts >= 2].index)
    ]

    variation = paired.groupby("uid").phq9.nunique()
    paired = paired[
        paired.uid.isin(variation[variation >= 2].index)
    ]

    print("\nTHREE-WAY COMPARISON: SAME WINDOWS")
    print("Participants:", paired.uid.nunique())
    print("Windows:", len(paired))

    if paired.uid.nunique() >= 5:
        for label, col in (
            ("Original", "original_distance_km"),
            ("Masked", "masked_distance_km"),
            ("Reconstructed", "reconstructed_distance_km")
        ):
            value = within_person_association(paired, col)
            print(f"{label}: {value:.3f}")
    else:
        print("Insufficient repeated reconstructed windows.")
        print("No three-way clinical association estimated.")

    print("\nExploratory QC-filtered raw distances.")
    print("Correlation is descriptive, not a causal effect.")
    print("Naturally missing GPS remains unresolved.")
    print("Overlapping clinical windows may not be independent.")
    print("Saved:", OUT)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    main()
