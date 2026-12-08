"""One-window clinical GPS distance pilot using existing Cortex-2.0 functions.

Run from Cortex-2.0 repo: PYTHONPATH=src python workflows/clinical_alignment/run_phq_distance_pilot.py
Only writes pilot results under outputs/clinical_alignment/. Never edits source data.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from cortex2_engine.features.gps_gap_imputation import ImputationConfig
from cortex2_engine.features.gps_shared_recomputation import recompute_multiple_timelines

CACHE = Path('outputs/trip_distance_validation/digital_clinic/cleaned_gps')
CLINICAL = Path.home() / 'dropbox_ali/Digital Clinic/hometime_phq_gad'
OUT = Path('outputs/clinical_alignment/phq_distance_pilot.csv')
DAY_MS = 86_400_000


def gps(uid, start_ms, end_ms):
    path = CACHE / uid / 'gps_cleaned.parquet'
    dataset = ds.dataset(str(path), format='parquet')
    table = dataset.to_table(
        columns=['timestamp', 'latitude', 'longitude', 'accuracy'],
        filter=(ds.field('timestamp') >= int(start_ms)) &
               (ds.field('timestamp') <= int(end_ms)),
    )
    return (table.to_pandas().sort_values('timestamp')
            .drop_duplicates('timestamp').reset_index(drop=True))


def make_donors(fixes, max_donors=60):
    if fixes.empty:
        return []
    t = fixes.timestamp.to_numpy(np.int64)
    cuts = np.r_[0, np.flatnonzero(np.diff(t) > 60_000) + 1, len(t)]
    groups = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        part = fixes.iloc[a:b].reset_index(drop=True)
        if len(part) >= 3 and part.timestamp.iloc[-1] - part.timestamp.iloc[0] >= 60_000:
            groups.append(part)
    groups.sort(key=lambda g: (-len(g), int(g.timestamp.iloc[0])))
    return groups[:max_donors]


def candidates():
    phq = pd.read_csv(CLINICAL / 'phq_gad_totals.csv')
    phq = phq.loc[phq.scale.eq('PHQ-9')].copy()
    phq['assessment'] = pd.to_datetime(phq['datetime'], utc=True, errors='coerce')
    phq['phq9'] = pd.to_numeric(phq['total'], errors='coerce')
    phq = phq.dropna(subset=['assessment', 'phq9', 'pid'])
    daily = pd.read_csv(CLINICAL / 'hometime_daily.csv', usecols=['pid', 'uid', 'local_date', 'coverage_frac'])
    mapping = daily[['pid', 'uid']].dropna().drop_duplicates()
    if mapping.groupby('pid').uid.nunique().max() > 1:
        raise ValueError('Ambiguous pid to uid crosswalk; do not guess a participant')
    phq = phq.merge(mapping, on='pid', how='inner', validate='many_to_one')
    phq = phq.loc[phq.uid.map(lambda u: (CACHE / u / 'gps_cleaned.parquet').is_file())].copy()
    # Rank windows by approximate daily availability to test a well-observed case first.
    daily['local_date'] = pd.to_datetime(daily.local_date, errors='coerce')
    daily['coverage_frac'] = pd.to_numeric(daily.coverage_frac, errors='coerce').clip(0, 1)
    daily = daily.dropna(subset=['local_date', 'coverage_frac'])
    means = (daily.groupby(['uid', 'local_date'], as_index=False)['coverage_frac'].mean())
    week_score = []
    lookup = {(r.uid, r.local_date.date()): r.coverage_frac for r in means.itertuples(index=False)}
    for r in phq.itertuples(index=False):
        days = pd.date_range(r.assessment - pd.Timedelta(days=7), periods=8, freq='D')
        vals = [lookup.get((r.uid, d.date()), 0) for d in days]
        week_score.append(sum(vals))
    phq['availability_rank'] = week_score
    return phq.sort_values(['availability_rank', 'assessment'], ascending=[False, True])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--uid', help='Process this participant rather than automatically selecting one')
    ap.add_argument('--max-points', type=int, default=150_000,
                    help='Safety limit for one week (0 disables; no downsampling)')
    ap.add_argument('--draws', type=int, default=2)
    args = ap.parse_args()

    for path in (CACHE, CLINICAL / 'phq_gad_totals.csv', CLINICAL / 'hometime_daily.csv'):
        if not path.exists():
            raise SystemExit(f'Missing required input: {path}')
    if args.draws < 1:
        raise SystemExit('--draws must be at least 1')

    choices = candidates()
    if args.uid:
        choices = choices[choices.uid.eq(args.uid)]
    if choices.empty:
        raise SystemExit('No matching PHQ-9 assessments with cached GPS')

    selected = None
    for r in choices.itertuples(index=False):
        end = int(r.assessment.timestamp() * 1000)
        start = end - 7 * DAY_MS
        fixes = gps(r.uid, start, end)
        if len(fixes) < 10:
            continue
        if args.max_points and len(fixes) > args.max_points:
            continue
        selected = (r, start, end, fixes)
        break
    if selected is None:
        raise SystemExit('No eligible cached week under point limit; try --max-points 0 if necessary')

    r, start, end, fixes = selected
    # Past-only donor data: does not borrow observations after PHQ assessment.
    donor_fixes = gps(r.uid, start - 14 * DAY_MS, start - 1)
    donors = make_donors(donor_fixes)
    cfg = ImputationConfig(
        m=args.draws,
        seed=int(hashlib.sha256(str(r.uid).encode()).hexdigest()[:8], 16),
    )
    print(f'Participant: {r.uid}  PHQ-9: {r.phq9}  Assessment: {r.assessment}', flush=True)
    print(f'Observed GPS points: {len(fixes)}  Donor segments: {len(donors)}', flush=True)
    output = recompute_multiple_timelines(
        fixes, donors, start_ms=start, end_ms=end, imputation_config=cfg,
    )
    obs = output['observed_features']
    pooled = output['pooled'].set_index('feature')

    def pooled_value(feature):
        if feature not in pooled.index:
            return np.nan
        return float(pooled.loc[feature, 'estimate'])

    observed_km = float(obs.get('observed_smoothed_path_length_m', np.nan)) / 1000
    completed_km = pooled_value('path_length_m') / 1000
    imputed_km = pooled_value('imputed_path_length_m') / 1000
    all_complete = bool(output['pooled']['whole_window_complete'].all())
    observed_trips = obs.get('trip_count', np.nan)
    # No trip detection may be legitimate, but must not be mistaken for validated zero movement.
    status = str(output['imputation_status'])
    row = dict(uid=r.uid, pid=r.pid, assessment_utc=r.assessment.isoformat(),
               phq9=r.phq9, window_start_ms=start, window_end_ms=end,
               gps_points=len(fixes), donor_segments=len(donors),
               observed_trip_count=observed_trips,
               observed_supported_hours=float(obs.get('observed_supported_duration_ms', 0)) / 3_600_000,
               observed_distance_km=observed_km,
               imputed_distance_km=imputed_km,
               combined_distance_km=completed_km,
               imputation_status=status, whole_window_complete=all_complete,
               unresolved_gap_attempt_fraction=float(output['pooled']['unresolved_gap_attempt_fraction'].iloc[0]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(OUT, index=False)
    print('\nRESULT (pilot, not clinical association):')
    for k, v in row.items():
        if k in ('pid', 'window_start_ms', 'window_end_ms'):
            continue
        print(f'{k}: {v}')

    print("\n=== DISTANCE AND IMPUTATION DIAGNOSTICS ===")

    print("\nOBSERVED GPS")
    for key in (
        "trip_count",
        "raw_path_length_m",
        "observed_smoothed_path_length_m",
        "displacement_m",
        "observed_supported_duration_ms",
    ):
        print(f"{key}: {obs.get(key)}")

    print("\nIMPUTATION GAPS")
    gaps = output["gap_diagnostics"]
    print("Gap records:", len(gaps))

    if not gaps.empty:
        if "gap_type" in gaps:
            print("\nGap types:")
            print(gaps["gap_type"].value_counts(dropna=False).to_string())

        if "imputed" in gaps:
            print("\nImputation success:")
            print(gaps["imputed"].value_counts(dropna=False).to_string())

        if "gap_ms" in gaps:
            for status, group in gaps.groupby("imputed", dropna=False):
                print(
                    f"imputed={status}: "
                    f"{group.gap_ms.sum() / 3_600_000:.2f} gap-hours "
                    "(summed over attempts)"
                )

        for col in gaps.columns:
            if any(term in col.lower() for term in
                   ("reason", "failure", "status")):
                print(f"\\n{col}:")
                print(gaps[col].value_counts(dropna=False).head(10).to_string())

    print("\nCOMPLETION PER IMPUTATION")
    print(output["completion_diagnostics"].to_string(index=False))

    print("\nDISTANCE PER IMPUTATION (m)")
    estimates = output["completed_timeline_estimates"]
    columns = [
        "imputation", "trip_count",
        "observed_smoothed_path_length_m",
        "imputed_path_length_m", "path_length_m",
    ]
    print(estimates[[c for c in columns if c in estimates]].to_string(index=False))

    if observed_trips == 0:
        print('CAUTION: 0 detected trips; verify trip detection before interpreting zero distance.')
    if not all_complete:
        print('CAUTION: Imputation incomplete; combined distance is NOT a full-week estimate.')
    print(f'Saved: {OUT}')


if __name__ == '__main__':
    main()
