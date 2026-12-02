"""
Smoke test for the life space polygon using the upstream GPS preprocessing
from workflows/run_gps_imputed_clinical_features.py (via gps_shared_recomputation).

Only for visual inspection: no assertions. Observed fixes only.

Skipped on purpose (all depend on gps_trip_features):
  - place visits / observed trips / smoothed trip path distances
  - trip-based imputation donors
  - gap imputation (needs trip donors) and home time

Preprocessing mirrors recompute_timeline() in gps_shared_recomputation.py:
  clean_gps_fixes -> build_gps_intervals -> add_gps_spatial_semantics
  -> add_gps_trajectory_plausibility -> plausible/supported mask
  -> build_anchor_compatible_location_episodes -> build_place_candidates
  -> build_life_space_polygon(places)

This module deliberately does NOT import gps_shared_recomputation, because
that module imports gps_trip_features at module level.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from cortex2_engine.features.gps_anchor_episodes import build_anchor_compatible_location_episodes
from cortex2_engine.features.gps_intervals import build_gps_intervals
from cortex2_engine.features.gps_life_space import build_life_space_polygon, cartesian_transform, compute_geographic_centroid
from cortex2_engine.features.gps_pipeline_qc import GPSQCConfig, clean_gps_fixes
from cortex2_engine.features.gps_place_candidates import build_place_candidates
from cortex2_engine.features.gps_spatial_semantics import add_gps_spatial_semantics
from cortex2_engine.features.gps_trajectory_plausibility import add_gps_trajectory_plausibility


USERS_FIRST_10 = ['U0010007464', 'U0014599842', 'U0015175710', 'U0069924528', 'U0089491651', 'U0133360788', 'U0151129791', 'U0155183941', 'U0188390646', 'U0203726787']
GPS_PATH = Path('/Users/henryrenninger/dropbox_ali/Digital Clinic/passive/gps')
OUTPUT_DIRECTORY = Path('/Users/henryrenninger/BIDMC/Cortex/Life Space Smoke Test/Plots_Pipeline')

COLUMNS = ['timestamp', 'latitude', 'longitude', 'accuracy']
MAX_GAP_MS = 60_000
PLACE_MULTIPLIER = 1.0  # same validated value as run_gps_imputed_clinical_features.py


def load_user_gps(user, gps_path):
    files = list(gps_path.glob(f'gps_{user}_*.csv'))
    df = pd.concat((pd.read_csv(f, index_col=0) for f in files), ignore_index=True)
    return df.sort_values('timestamp').reset_index(drop=True)


def preprocess_to_places(raw):
    """Run the shared GPS preprocessing and return (cleaned fixes, places)."""
    qc = GPSQCConfig(max_gap_ms=MAX_GAP_MS)
    cleaned = clean_gps_fixes(raw[COLUMNS], qc)
    if len(cleaned) < 2:
        return cleaned, None

    edges = build_gps_intervals(
        cleaned,
        window_start_ms=int(cleaned.timestamp.min()),
        window_end_ms=int(cleaned.timestamp.max()) + 1,
        max_gap_ms=MAX_GAP_MS,
    )
    if edges.empty:
        return cleaned, None

    spatial = add_gps_spatial_semantics(edges.copy())
    trajectory = add_gps_trajectory_plausibility(spatial, max_plausible_speed_kmh=qc.max_speed_kmh)
    good = (trajectory.supported.fillna(False).astype(bool)
            & ~trajectory.trajectory_status.eq('implausible_speed'))
    if not good.any():
        return cleaned, None

    episodes = build_anchor_compatible_location_episodes(spatial.loc[good].copy())
    if episodes.empty:
        return cleaned, None

    assignments, places = build_place_candidates(episodes, compatibility_multiplier=PLACE_MULTIPLIER)
    if assignments.empty or places.empty:
        return cleaned, None
    return cleaned, places


def plot_life_space(fixes, places, hull, area):
    lats = places['representative_latitude'].to_numpy(float)
    lons = places['representative_longitude'].to_numpy(float)
    h_lats, h_lons = hull[:, 0], hull[:, 1]

    lat_0, lon_0 = compute_geographic_centroid(lats, lons)
    fx, fy = cartesian_transform(fixes['latitude'].to_numpy(float), fixes['longitude'].to_numpy(float), lat_0, lon_0)
    px, py = cartesian_transform(lats, lons, lat_0, lon_0)
    hx, hy = cartesian_transform(h_lats, h_lons, lat_0, lon_0)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(fx / 1000, fy / 1000, s=2, alpha=0.15, color='lightgray', label='Cleaned GPS fixes')
    ax.scatter(px / 1000, py / 1000, s=6, alpha=0.6, color='gray', label='Place candidates')
    ax.add_patch(Polygon(np.array([hx / 1000, hy / 1000]).T, closed=True,
                         facecolor='blue', edgecolor='blue', alpha=0.2, linewidth=1.8))
    ax.scatter(hx / 1000, hy / 1000, s=25, color='blue', label='Hull vertices')
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xlabel('West -> East (km)')
    ax.set_ylabel('South -> North (km)')
    ax.set_title(f'Life space: {area / 1_000_000:.2f} km^2')
    ax.legend()
    ax.grid(alpha=0.15)


def main():
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for user in USERS_FIRST_10:
        raw = load_user_gps(user, GPS_PATH)
        cleaned, places = preprocess_to_places(raw)
        if places is None:
            print(f'{user}: insufficient data after preprocessing, skipped')
            continue
        # build_life_space_polygon reads representative_latitude/longitude from places
        area, hull = build_life_space_polygon(places)
        print(f'{user}: {len(cleaned)} clean fixes, {len(places)} places, area {area / 1_000_000:.2f} km^2')
        plot_life_space(cleaned, places, hull, area)
        plt.savefig(OUTPUT_DIRECTORY / f'life_space_pipeline_{user}.png')
        plt.close()


if __name__ == '__main__':
    main()
