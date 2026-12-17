"""Cortex-2.0 shared recomputation on observed and imputed GPS timelines.

The same location episode, place, visit, trip and smoothing functions are
used on each timeline. The observed-only output remains separate from the
completed-timeline output. Quantiles are NOT calibrated confidence intervals.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from cortex2_engine.features.gps_intervals import build_gps_intervals
from cortex2_engine.features.gps_spatial_semantics import add_gps_spatial_semantics
from cortex2_engine.features.gps_trajectory_plausibility import add_gps_trajectory_plausibility
from cortex2_engine.features.gps_anchor_episodes import build_anchor_compatible_location_episodes
from cortex2_engine.features.gps_place_candidates import build_place_candidates
from cortex2_engine.features.gps_trip_features import (
    build_place_visits, build_observed_trips, add_smoothed_trip_path_distances,
)
from cortex2_engine.features.gps_significant_places import (
    max_place_diameter_m, max_distance_from_home_m,
    n_significant_places, n_significant_transitions,
)
from cortex2_engine.features.gps_gap_imputation import (
    ImputationConfig, impute_timelines, find_long_gaps,
)
from cortex2_engine.features.gps_home_shared import HomeConfig, calculate_home_time
from cortex2_engine.features.gps_pipeline_qc import GPSQCConfig, clean_gps_fixes


def annotate_interval_provenance(edges, fixes):
    result = edges.copy()
    if result.empty:
        result["involves_imputation"] = pd.Series(dtype=bool)
        return result
    if "imputed" not in fixes.columns:
        result["involves_imputation"] = False
        return result
    x = fixes[["timestamp", "imputed"]].copy()
    x["timestamp"] = pd.to_numeric(x.timestamp, errors="coerce")
    lookup = x.dropna(subset=["timestamp"]).groupby("timestamp").imputed.any()
    start = result.start_ms.map(lookup)
    end = result.end_ms.map(lookup)
    # Unmatched endpoints are not asserted to be observed.
    if start.isna().any() or end.isna().any():
        raise ValueError("Interval endpoints could not be matched to GPS provenance")
    result["involves_imputation"] = start.astype(bool) | end.astype(bool)
    return result


def annotate_trip_imputation_provenance(trips, edges):
    out = trips.copy()
    if out.empty:
        out["trip_provenance"] = pd.Series(dtype="object")
        return out
    if not {"trip_start_ms", "trip_end_ms"}.issubset(out.columns):
        raise ValueError("Trips are missing time boundaries")
    labels = []
    for trip in out.itertuples(index=False):
        e = edges.loc[(edges.start_ms < trip.trip_end_ms) & (edges.end_ms > trip.trip_start_ms)]
        if e.empty or not e.supported.fillna(False).all():
            labels.append("unknown")
        elif e.involves_imputation.any():
            labels.append("imputed")
        else:
            labels.append("observed")
    out["trip_provenance"] = labels
    return out


def recompute_timeline(fixes, *, start_ms, end_ms, max_gap_ms=60_000,
                       compatibility_multiplier=1.0,
                       min_endpoint_dwell_ms=600_000,
                       acceleration_noise_density_m_s1p5=1.0,
                       home_config=None, qc_config=None, return_intermediates=False):
    """Recompute mobility in one window using the same Cortex place substrate.

    For home inference, fixes must span enough reference nights; otherwise
    home_time_ms remains missing. Never infer home from a single day's mode.
    """

    intermediates = {
        name: pd.DataFrame()
        for name in (
            "fixes", "intervals", "trajectory", "episodes",
            "assignments", "places", "visits", "trips"
        )
    }

    def _deliver():
        if return_intermediates:
            return results, intermediates
        return results

    # Shared QC is applied to both observed and completed timelines.
    qc = qc_config or GPSQCConfig(max_gap_ms=max_gap_ms)
    fixes = clean_gps_fixes(fixes, qc)
    if return_intermediates:
        intermediates["fixes"] = fixes.copy()
    edges = build_gps_intervals(
        fixes, window_start_ms=int(start_ms), window_end_ms=int(end_ms),
        max_gap_ms=int(max_gap_ms),
    )
    if return_intermediates:
        intermediates["intervals"] = edges.copy()
    edges = annotate_interval_provenance(edges, fixes)
    results = {
        "trip_count": np.nan, "path_length_m": np.nan,
        "displacement_m": np.nan, "endpoint_displacement_m": np.nan,
        "raw_path_length_m": np.nan, "observed_smoothed_path_length_m": np.nan,
        "imputed_path_length_m": np.nan, "home_time_ms": np.nan,
        "home_status": "insufficient_observability", "supported_duration_ms": 0.0,
        "observed_supported_duration_ms": 0.0, "imputed_supported_duration_ms": 0.0,
        "geographic_diameter_m": np.nan, "max_distance_from_home_m": np.nan,
        "n_significant_places": np.nan, "n_significant_transitions": np.nan,
    }
    # Distance completeness diagnostics.
    results.update(
        observed_partial_path_length_m=np.nan,
        n_trips_smoothed=0,
        n_trips_failed_smoothing=0,
        observed_distance_complete=False,
    )
    results.update(
        observed_trip_count=0,
        partially_observed_trip_count=0,
        unsupported_transition_count=0,
    )
    if edges.empty:
        return _deliver()
    spatial_all = add_gps_spatial_semantics(edges.copy())
    trajectory = add_gps_trajectory_plausibility(
        spatial_all, max_plausible_speed_kmh=qc.max_speed_kmh)
    if return_intermediates:
        intermediates["trajectory"] = trajectory.copy()
    good = (trajectory.supported.fillna(False).astype(bool)
            & ~trajectory.trajectory_status.eq("implausible_speed"))
    # Do not confuse GPS time support with physically plausible edges.
    # Keep the same valid mask for observed and imputed branches.
    results["observed_supported_duration_ms"] = float(
        edges.loc[good & ~edges.involves_imputation, "duration_ms"].sum())
    results["imputed_supported_duration_ms"] = float(
        edges.loc[good & edges.involves_imputation, "duration_ms"].sum())
    results["supported_duration_ms"] = (
        results["observed_supported_duration_ms"] +
        results["imputed_supported_duration_ms"])
    if not good.any():
        return _deliver()
    # Location microsegments use only temporally supported and
    # trajectory-plausible edges.
    episodes = build_anchor_compatible_location_episodes(
        spatial_all.loc[good].copy())
    if return_intermediates:
        intermediates["episodes"] = episodes.copy()
    if episodes.empty:
        return _deliver()
    assignments, places = build_place_candidates(
        episodes, compatibility_multiplier=compatibility_multiplier)
    if return_intermediates:
        intermediates["assignments"] = assignments.copy()
        intermediates["places"] = places.copy()
    if assignments.empty or places.empty:
        return _deliver()
    results["geographic_diameter_m"] = max_place_diameter_m(places)
    visits = build_place_visits(assignments, min_endpoint_dwell_ms=min_endpoint_dwell_ms)
    results["n_significant_places"] = n_significant_places(visits)
    results["n_significant_transitions"] = n_significant_transitions(visits)
    if return_intermediates:
        intermediates["visits"] = visits.copy()
    trips = build_observed_trips(trajectory, visits, places)
    if return_intermediates:
        intermediates["trips"] = trips.copy()
    trips = annotate_trip_imputation_provenance(trips, edges)
    results["trip_count"] = int(len(trips))
    results["observed_trip_count"] = int(
        trips.trip_observation_status.eq("observed_trip").sum()
    )
    results["partially_observed_trip_count"] = int(
        trips.trip_observation_status.eq("partially_observed_trip").sum()
    )
    results["unsupported_transition_count"] = int(
        trips.trip_observation_status.eq("unsupported_transition").sum()
    )
    results["trip_count_imputed"] = int((trips.trip_provenance == "imputed").sum())
    if len(trips):
        # CORTEX2_SEPARATED_DISTANCE_V1
        # Smooth measured GPS only. Synthetic locations must not
        # be passed to Kalman/RTS as measured GPS observations.
        observed_edges = trajectory.loc[
            ~trajectory.involves_imputation.fillna(False)
        ].copy()

        trips = add_smoothed_trip_path_distances(
            observed_edges,
            trips,
            acceleration_noise_density_m_s1p5=
                acceleration_noise_density_m_s1p5,
        )
        if return_intermediates:
            intermediates["trips"] = trips.copy()

        observed_parts = []
        imputed_parts = []

        for tr in trips.itertuples(index=False):
            within = trajectory.loc[
                (trajectory.start_ms >= tr.trip_start_ms)
                & (trajectory.end_ms <= tr.trip_end_ms)
            ].copy()

            plausible = (
                within.supported.fillna(False).astype(bool)
                & ~within.trajectory_status.eq("implausible_speed")
            )
            synthetic = (
                within.involves_imputation.fillna(False).astype(bool)
            )

            real_edges = within.loc[plausible & ~synthetic]
            imputed_edges = within.loc[synthetic]
            valid_imputed_edges = within.loc[plausible & synthetic]

            observed_m = float(
                getattr(tr, "path_distance_smooth_obs_m", np.nan)
            )

            # Zero observed distance is valid for a synthetic-only trip.
            # Otherwise preserve NaN when observed distance is unavailable.
            if real_edges.empty and not imputed_edges.empty:
                observed_m = 0.0

            if imputed_edges.empty:
                imputed_m = 0.0
            elif len(valid_imputed_edges) != len(imputed_edges):
                imputed_m = np.nan
            else:
                imputed_m = float(
                    pd.to_numeric(
                        valid_imputed_edges.distance_m,
                        errors="coerce",
                    ).sum(min_count=len(valid_imputed_edges))
                )

            observed_parts.append(observed_m)
            imputed_parts.append(imputed_m)

        trips["path_distance_observed_smooth_m"] = observed_parts
        trips["path_distance_imputed_m"] = imputed_parts
        trips["path_distance_combined_m"] = (
            trips.path_distance_observed_smooth_m
            + trips.path_distance_imputed_m
        )

        def strict_sum(values):
            values = pd.to_numeric(values, errors="coerce")
            if values.isna().any():
                return np.nan
            return float(values.sum())

        observed_values = pd.to_numeric(
            trips.path_distance_observed_smooth_m,
            errors="coerce",
        )

        n_smoothed = int(observed_values.notna().sum())
        n_failed = int(observed_values.isna().sum())

        results["n_trips_smoothed"] = n_smoothed
        results["n_trips_failed_smoothing"] = n_failed
        results["observed_distance_complete"] = (n_failed == 0)

        # Partial distance: sum valid estimates without replacing
        # failed estimates with zero.
        results["observed_partial_path_length_m"] = (
            float(observed_values.sum())
            if n_smoothed > 0 else np.nan
        )

        # Preserve the original strict output.
        results["observed_smoothed_path_length_m"] = strict_sum(
            trips.path_distance_observed_smooth_m
        )
        results["imputed_path_length_m"] = strict_sum(
            trips.path_distance_imputed_m
        )
        for out, col in (
            ("path_length_m", "path_distance_combined_m"),
            ("displacement_m", "place_displacement_obs_m"),
            ("endpoint_displacement_m", "endpoint_displacement_obs_m"),
            ("raw_path_length_m", "path_distance_raw_obs_m"),
        ):
            if col not in trips.columns:
                raise ValueError(f"Trip estimator missing column {col}")
            results[out] = float(trips[col].sum(min_count=1))
            if out == "path_length_m" and trips[col].isna().any():
                results[out] = np.nan
    else:
        results["observed_partial_path_length_m"] = 0.0
        results["observed_distance_complete"] = True
        # No trips can be a valid zero; avoid zero on unsupported windows.
        results.update(observed_smoothed_path_length_m=0.0, imputed_path_length_m=0.0, path_length_m=0.0, displacement_m=0.0,
                       endpoint_displacement_m=0.0, raw_path_length_m=0.0)
    home = calculate_home_time(
        assignments, supported_duration_ms=results["supported_duration_ms"],
        start_ms=start_ms, end_ms=end_ms, config=home_config or HomeConfig())
    results.update(home)
    results["max_distance_from_home_m"] = max_distance_from_home_m(places, results["home_place_candidate_id"])
    return _deliver()


def audit_completed_timeline(timeline, max_gap_ms=60_000, *,
                             start_ms=None, end_ms=None):
    gaps = find_long_gaps(timeline, max_gap_ms)
    spans = gaps.gap_ms.tolist()
    if start_ms is not None and end_ms is not None:
        ts = pd.to_numeric(timeline.timestamp, errors="coerce").dropna()
        if ts.empty:
            spans.append(int(end_ms) - int(start_ms))
        else:
            spans.extend([
                max(0, int(ts.min()) - int(start_ms)),
                max(0, int(end_ms) - int(ts.max())),
            ])
    spans = [int(v) for v in spans if v > 0]
    return {
        "temporally_complete": bool(len(timeline) >= 2 and not spans),
        "n_remaining_gaps": len(spans),
        "max_remaining_gap_ms": float(max(spans)) if spans else 0.0,
        "unresolved_duration_ms": float(sum(spans)),
    }


def pool_completed_mobility_features(estimates, completion):
    """Summarize the M complete timelines. No confidence-interval claim."""
    names = ("trip_count", "path_length_m", "observed_smoothed_path_length_m", "imputed_path_length_m", "displacement_m", "endpoint_displacement_m", "raw_path_length_m", "home_time_ms", "geographic_diameter_m", "max_distance_from_home_m", "n_significant_places", "n_significant_transitions")
    if estimates.empty or completion.empty or len(estimates) != len(completion):
        raise ValueError("Empty or misaligned imputation results")
    if not estimates.imputation.equals(completion.imputation):
        raise ValueError("Misaligned imputation IDs")
    complete = bool(completion.temporally_complete.fillna(False).all())
    rows = []
    for name in names:
        values = (pd.to_numeric(estimates[name], errors="coerce").to_numpy(float)
                  if name in estimates else np.full(len(estimates), np.nan))
        valid = np.isfinite(values).all()
        rows.append({
            "feature": name,
            "estimate": float(values.mean()) if valid else np.nan,
            "lower95": float(np.quantile(values, 0.025)) if valid else np.nan,
            "upper95": float(np.quantile(values, 0.975)) if valid else np.nan,
            "interval_type": (("descriptive_imputation_range_not_CI" if complete
                               else "partial_support_descriptive_not_CI")
                              if valid else "missing_feature"),
            "n_imputations": int(np.isfinite(values).sum()),
        })
    return pd.DataFrame(rows)


def recompute_multiple_timelines(fixes, donors, *, start_ms, end_ms,
                                 stay_donors=None,
                                 imputation_config=None, **kwargs):
    cfg = imputation_config or ImputationConfig()
    # Clean ONCE. Both observed and imputed branches receive identical
    # observed fixes; differences are due to imputation, not filtering.
    qc_config = kwargs.pop("qc_config", None) or GPSQCConfig(max_gap_ms=cfg.max_supported_gap_ms)
    observed = fixes.loc[~fixes.imputed.fillna(False).astype(bool)].copy() if "imputed" in fixes else fixes.copy()
    observed = clean_gps_fixes(observed, qc_config)
    kwargs["qc_config"] = qc_config
    observed_features = recompute_timeline(
        observed, start_ms=start_ms, end_ms=end_ms, max_gap_ms=cfg.max_supported_gap_ms, **kwargs)
    timelines, diagnostics = impute_timelines(
        observed, donors, config=cfg, stay_donors=stay_donors,
        window_start_ms=start_ms, window_end_ms=end_ms)
    records, checks = [], []
    for i, timeline in enumerate(timelines):
        check = audit_completed_timeline(
            timeline, cfg.max_supported_gap_ms,
            start_ms=start_ms, end_ms=end_ms)
        checks.append({"imputation": i, **check})
        features = recompute_timeline(
            timeline, start_ms=start_ms, end_ms=end_ms,
            max_gap_ms=cfg.max_supported_gap_ms, **kwargs)
        records.append({"imputation": i, **features})
    estimates = pd.DataFrame(records)
    completion = pd.DataFrame(checks)
    pooled = pool_completed_mobility_features(estimates, completion)
    unresolved = int((~diagnostics.imputed.astype(bool)).sum()) if len(diagnostics) else 0
    complete = bool(completion.temporally_complete.all()) and unresolved == 0
    total_gap_ms = float(diagnostics.gap_ms.sum()) if len(diagnostics) else 0.0
    unresolved_gap_ms = float(diagnostics.loc[~diagnostics.imputed.astype(bool), "gap_ms"].sum()) if len(diagnostics) else 0.0
    # Do not call partially observed windows complete or treat them as zero movement.
    pooled["unresolved_gap_duration_fraction"] = (
        unresolved_gap_ms / total_gap_ms if total_gap_ms else 0.0)
    status = "observed_only" if diagnostics.empty else (
        "candidate_imputation_complete" if complete else "incomplete_imputation")
    # Report estimates for successfully reconstructed portions, but do not
    # mislabel them as whole-window estimates when gaps remain unresolved.
    pooled["whole_window_complete"] = complete
    pooled["unresolved_gap_attempt_fraction"] = (unresolved / len(diagnostics)) if len(diagnostics) else 0.0
    if not complete:
        pooled["interval_type"] = "partial_support_descriptive_not_CI"
    # These are descriptive conditional estimates, never calibrated 95% CIs.
    return {
        "observed_features": observed_features,
        "completed_timeline_estimates": estimates,
        "estimates": estimates,
        "pooled": pooled,
        "gap_diagnostics": diagnostics,
        "completion_diagnostics": completion,
        "imputation_status": status,
        "n_gaps": len(diagnostics.drop_duplicates(["start_ms", "end_ms"])) if len(diagnostics) else 0,
        "n_unresolved_imputation_attempts": unresolved,
    }
