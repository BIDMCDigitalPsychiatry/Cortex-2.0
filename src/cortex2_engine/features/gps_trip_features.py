from __future__ import annotations

import math
import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6_371_008.8
ACCURACY68_TO_AXIS_SIGMA = math.sqrt(-2.0 * math.log(1.0 - 0.68))


def _haversine(lat1, lon1, lat2, lon2):
    lat1 = np.deg2rad(np.asarray(lat1, dtype=float))
    lon1 = np.deg2rad(np.asarray(lon1, dtype=float))
    lat2 = np.deg2rad(np.asarray(lat2, dtype=float))
    lon2 = np.deg2rad(np.asarray(lon2, dtype=float))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _place_lookup(places: pd.DataFrame) -> dict[int, tuple[float, float]]:
    required = {
        "place_candidate_id",
        "representative_latitude",
        "representative_longitude",
    }
    missing = required - set(places.columns)
    if missing:
        raise ValueError(
            "Missing required place columns: "
            + ", ".join(sorted(missing))
        )

    result = {}
    for row in places.itertuples(index=False):
        if (
            np.isfinite(row.place_candidate_id)
            and np.isfinite(row.representative_latitude)
            and np.isfinite(row.representative_longitude)
        ):
            result[int(row.place_candidate_id)] = (
                float(row.representative_latitude),
                float(row.representative_longitude),
            )
    return result


def build_place_visits(
    assignments: pd.DataFrame,
    min_endpoint_dwell_ms: float = 600_000,
) -> pd.DataFrame:
    """Best-effort reconstruction from the Nov 16 chat version."""
    cols = [
        "visit_id", "place_candidate_id", "visit_start_ms", "visit_end_ms",
        "visit_duration_ms", "n_microsegments", "qualifies_as_trip_endpoint",
    ]
    if assignments is None or assignments.empty:
        return pd.DataFrame(columns=cols)

    x = assignments.copy()
    start_col = next(
        (c for c in ("episode_start_ms", "start_ms") if c in x.columns),
        None,
    )
    end_col = next(
        (c for c in ("episode_end_ms", "end_ms") if c in x.columns),
        None,
    )
    if (
        start_col is None
        or end_col is None
        or "place_candidate_id" not in x.columns
    ):
        raise ValueError("Assignments are missing place/time columns")

    x[start_col] = pd.to_numeric(x[start_col], errors="coerce")
    x[end_col] = pd.to_numeric(x[end_col], errors="coerce")
    x["place_candidate_id"] = pd.to_numeric(
        x["place_candidate_id"], errors="coerce"
    )
    x = x.dropna(
        subset=[start_col, end_col, "place_candidate_id"]
    ).sort_values([start_col, end_col])

    rows = []
    cur = None
    for r in x.itertuples(index=False):
        start = int(getattr(r, start_col))
        end = int(getattr(r, end_col))
        place = int(r.place_candidate_id)
        if cur is None:
            cur = [place, start, end, 1]
        elif place == cur[0] and start <= cur[2]:
            cur[2] = max(cur[2], end)
            cur[3] += 1
        else:
            rows.append(cur)
            cur = [place, start, end, 1]
    if cur is not None:
        rows.append(cur)

    out = pd.DataFrame(
        rows,
        columns=[
            "place_candidate_id", "visit_start_ms",
            "visit_end_ms", "n_microsegments",
        ],
    )
    out["visit_duration_ms"] = out.visit_end_ms - out.visit_start_ms
    out["qualifies_as_trip_endpoint"] = (
        out.visit_duration_ms >= min_endpoint_dwell_ms
    )
    out.insert(0, "visit_id", np.arange(len(out), dtype=int))
    return out[cols]


def build_observed_trips(
    trajectory: pd.DataFrame,
    visits: pd.DataFrame,
    places: pd.DataFrame,
) -> pd.DataFrame:
    """Best-effort reconstruction of the historically documented trip builder."""
    columns = [
        "trip_id", "origin_visit_id", "destination_visit_id",
        "origin_place_candidate_id", "destination_place_candidate_id",
        "trip_type", "trip_start_ms", "trip_end_ms",
        "trip_elapsed_duration_ms", "supported_duration_ms",
        "supported_fraction", "path_distance_raw_obs_m",
        "place_displacement_obs_m", "endpoint_displacement_obs_m",
        "n_trip_edges", "n_supported_edges",
        "n_implausible_speed_edges",
        "trip_observation_status",
    ]
    if (
        trajectory is None or trajectory.empty
        or visits is None or visits.empty
        or places is None or places.empty
    ):
        return pd.DataFrame(columns=columns)

    v = visits.copy()
    if "qualifies_as_trip_endpoint" in v:
        v = v[v.qualifies_as_trip_endpoint.fillna(False)]
    v = v.sort_values("visit_start_ms").reset_index(drop=True)
    if len(v) < 2:
        return pd.DataFrame(columns=columns)

    lookup = _place_lookup(places)
    rows = []

    for i in range(len(v) - 1):
        a = v.iloc[i]
        b = v.iloc[i + 1]
        trip_start_ms = int(a.visit_end_ms)
        trip_end_ms = int(b.visit_start_ms)
        if trip_end_ms <= trip_start_ms:
            continue

        # Exact Nov 16 bug fix recovered from history:
        trip_elapsed_duration_ms = trip_end_ms - trip_start_ms

        origin = int(a.place_candidate_id)
        destination = int(b.place_candidate_id)
        same_place = origin == destination

        e = trajectory[
            (trajectory.start_ms >= trip_start_ms)
            & (trajectory.end_ms <= trip_end_ms)
        ].copy()

        supported = e.supported.fillna(False).astype(bool)
        supported_duration_ms = float(
            pd.to_numeric(
                e.loc[supported, "duration_ms"], errors="coerce"
            ).fillna(0).sum()
        )

        implausible = pd.Series(False, index=e.index)
        if "trajectory_status" in e.columns:
            implausible = e.trajectory_status.eq("implausible_speed")

        good = supported & ~implausible

        if "distance_m" in e.columns and good.any():
            raw = float(
                pd.to_numeric(
                    e.loc[good, "distance_m"], errors="coerce"
                ).sum(min_count=1)
            )
        else:
            raw = np.nan

        if not good.any():
            observation_status = "unsupported_transition"
        elif supported_duration_ms < trip_elapsed_duration_ms - 1:
            observation_status = "partially_observed_trip"
        else:
            observation_status = "observed_trip"

        p0 = lookup.get(origin)
        p1 = lookup.get(destination)
        place_disp = (
            float(_haversine(p0[0], p0[1], p1[0], p1[1]))
            if p0 is not None and p1 is not None
            else np.nan
        )

        endpoint_disp = np.nan
        req = {
            "start_latitude", "start_longitude",
            "end_latitude", "end_longitude",
        }
        if len(e) and req.issubset(e.columns):
            first = e.iloc[0]
            last = e.iloc[-1]
            endpoint_disp = float(
                _haversine(
                    first.start_latitude,
                    first.start_longitude,
                    last.end_latitude,
                    last.end_longitude,
                )
            )

        rows.append({
            "trip_id": len(rows),
            "origin_visit_id": int(a.visit_id),
            "destination_visit_id": int(b.visit_id),
            "origin_place_candidate_id": origin,
            "destination_place_candidate_id": destination,
            "trip_type": (
                "same_place_excursion" if same_place else "between_place"
            ),
            "trip_start_ms": trip_start_ms,
            "trip_end_ms": trip_end_ms,
            "trip_elapsed_duration_ms": trip_elapsed_duration_ms,
            "supported_duration_ms": supported_duration_ms,
            "supported_fraction": (
                supported_duration_ms / trip_elapsed_duration_ms
            ),
            "path_distance_raw_obs_m": raw,
            "place_displacement_obs_m": place_disp,
            "endpoint_displacement_obs_m": endpoint_disp,
            "n_trip_edges": int(len(e)),
            "n_supported_edges": int(good.sum()),
            "n_implausible_speed_edges": int((supported & implausible).sum()),
            "trip_observation_status": observation_status,
        })

    return pd.DataFrame(rows, columns=columns)


def _latlon_to_local_xy_m(latitude, longitude):
    lat = np.asarray(latitude, dtype=float)
    lon = np.asarray(longitude, dtype=float)
    lat0 = float(lat[0])
    lon0 = float(lon[0])
    x = (
        np.deg2rad(lon - lon0)
        * EARTH_RADIUS_M
        * np.cos(np.deg2rad(lat0))
    )
    y = np.deg2rad(lat - lat0) * EARTH_RADIUS_M
    return x, y


def _kalman_rts_xy(
    time_ms,
    x_obs,
    y_obs,
    accuracy_m,
    *,
    acceleration_noise_density_m_s1p5: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Recovered state model + Nov 16 continuous-white-noise Q patch."""
    t = np.asarray(time_ms, dtype=float)
    x_obs = np.asarray(x_obs, dtype=float)
    y_obs = np.asarray(y_obs, dtype=float)
    accuracy_m = np.asarray(accuracy_m, dtype=float)

    if len(t) < 2:
        raise ValueError("At least two observations are required")
    if np.any(np.diff(t) <= 0):
        raise ValueError("Timestamps must be strictly increasing")
    if np.any(~np.isfinite(accuracy_m)) or np.any(accuracy_m <= 0):
        raise ValueError("Accuracy must be finite and positive")

    dt0 = (t[1] - t[0]) / 1000.0
    state = np.array([
        x_obs[0], y_obs[0],
        (x_obs[1] - x_obs[0]) / dt0,
        (y_obs[1] - y_obs[0]) / dt0,
    ])
    sigma0 = accuracy_m[0] / ACCURACY68_TO_AXIS_SIGMA
    P = np.diag([sigma0**2, sigma0**2, 10_000.0, 10_000.0])
    H = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]])
    I = np.eye(4)

    n = len(t)
    xf = np.zeros((n, 4))
    Pf = np.zeros((n, 4, 4))
    xp = np.zeros((n, 4))
    Pp = np.zeros((n, 4, 4))
    Fs = np.zeros((n, 4, 4))

    xf[0], Pf[0], xp[0], Pp[0], Fs[0] = (
        state, P, state, P, np.eye(4)
    )

    q = float(acceleration_noise_density_m_s1p5) ** 2

    for k in range(1, n):
        dt = (t[k] - t[k - 1]) / 1000.0
        dt2, dt3 = dt * dt, dt * dt * dt
        F = np.array([
            [1., 0., dt, 0.],
            [0., 1., 0., dt],
            [0., 0., 1., 0.],
            [0., 0., 0., 1.],
        ])
        Q = q * np.array([
            [dt3/3., 0., dt2/2., 0.],
            [0., dt3/3., 0., dt2/2.],
            [dt2/2., 0., dt, 0.],
            [0., dt2/2., 0., dt],
        ])

        pred = F @ state
        Ppred = F @ P @ F.T + Q
        sigma = accuracy_m[k] / ACCURACY68_TO_AXIS_SIGMA
        R = np.diag([sigma**2, sigma**2])
        z = np.array([x_obs[k], y_obs[k]])
        S = H @ Ppred @ H.T + R
        K = np.linalg.solve(S.T, (Ppred @ H.T).T).T
        state = pred + K @ (z - H @ pred)

        KH = K @ H
        P = (I - KH) @ Ppred @ (I - KH).T + K @ R @ K.T

        xp[k], Pp[k], xf[k], Pf[k], Fs[k] = pred, Ppred, state, P, F

    xs = xf.copy()
    Ps = Pf.copy()
    for k in range(n - 2, -1, -1):
        C = np.linalg.solve(
            Pp[k + 1].T,
            (Pf[k] @ Fs[k + 1].T).T,
        ).T
        xs[k] = xf[k] + C @ (xs[k + 1] - xp[k + 1])
        Ps[k] = (
            Pf[k]
            + C @ (Ps[k + 1] - Pp[k + 1]) @ C.T
        )

    return xs[:, 0], xs[:, 1]


def _supported_trip_blocks(
    edges: pd.DataFrame,
    *,
    trip_start_ms: int,
    trip_end_ms: int,
) -> list[pd.DataFrame]:
    """Reconstructed; exact historical body was not retrievable."""
    x = edges[
        (edges.start_ms >= trip_start_ms)
        & (edges.end_ms <= trip_end_ms)
    ].copy()
    if x.empty:
        return []

    good = x.supported.fillna(False).astype(bool)
    if "trajectory_status" in x:
        good &= ~x.trajectory_status.eq("implausible_speed")
    x = x.sort_values(["start_ms", "end_ms"]).reset_index(drop=True)
    # Recalculate support after sorting and resetting indices.
    good = x.supported.fillna(False).astype(bool)
    if "trajectory_status" in x:
        good &= ~x.trajectory_status.eq("implausible_speed")

    blocks = []
    current = []
    for i, row in x.iterrows():
        if not bool(good.iloc[i]):
            if current:
                blocks.append(x.iloc[current].copy())
                current = []
            continue
        if current:
            prev = x.iloc[current[-1]]
            if int(row.start_ms) > int(prev.end_ms):
                blocks.append(x.iloc[current].copy())
                current = []
        current.append(i)
    if current:
        blocks.append(x.iloc[current].copy())
    return blocks


def _block_points(block: pd.DataFrame):
    req = {
        "start_ms", "end_ms",
        "start_latitude", "start_longitude",
        "end_latitude", "end_longitude",
    }
    if not req.issubset(block.columns):
        raise ValueError("Missing edge endpoint coordinates")

    t = [block.iloc[0].start_ms] + block.end_ms.tolist()
    lat = [block.iloc[0].start_latitude] + block.end_latitude.tolist()
    lon = [block.iloc[0].start_longitude] + block.end_longitude.tolist()

    if {
        "start_accuracy", "end_accuracy"
    }.issubset(block.columns):
        acc = (
            [block.iloc[0].start_accuracy]
            + block.end_accuracy.tolist()
        )
    elif {
        "start_accuracy_m", "end_accuracy_m"
    }.issubset(block.columns):
        acc = (
            [block.iloc[0].start_accuracy_m]
            + block.end_accuracy_m.tolist()
        )
    elif "max_endpoint_accuracy_m" in block.columns:
        acc = (
            [block.iloc[0].max_endpoint_accuracy_m]
            + block.max_endpoint_accuracy_m.tolist()
        )
    else:
        raise ValueError("Missing GPS accuracy for smoothing")

    return (
        np.asarray(t, dtype=float),
        np.asarray(lat, dtype=float),
        np.asarray(lon, dtype=float),
        np.asarray(acc, dtype=float),
    )


def compute_smoothed_trip_path_distance(
    edges: pd.DataFrame,
    *,
    trip_start_ms: int,
    trip_end_ms: int,
    acceleration_noise_density_m_s1p5: float = 1.0,
) -> dict:
    blocks = _supported_trip_blocks(
        edges,
        trip_start_ms=trip_start_ms,
        trip_end_ms=trip_end_ms,
    )
    total_distance_m = 0.0
    total_supported_ms = 0.0
    total_smoothed_ms = 0.0
    n_smoothed_blocks = 0
    n_unsmoothed_blocks = 0
    n_smoothed_fixes = 0

    for block in blocks:
        block_ms = float(
            pd.to_numeric(
                block.duration_ms, errors="coerce"
            ).fillna(0).sum()
        )
        total_supported_ms += block_ms

        try:
            t, lat, lon, acc = _block_points(block)
            valid = (
                np.isfinite(t)
                & np.isfinite(lat)
                & np.isfinite(lon)
                & np.isfinite(acc)
                & (acc > 0)
            )
            t, lat, lon, acc = (
                t[valid], lat[valid], lon[valid], acc[valid]
            )
            if len(t) < 2 or np.any(np.diff(t) <= 0):
                raise ValueError("Invalid smoothing block")

            x, y = _latlon_to_local_xy_m(lat, lon)
            xs, ys = _kalman_rts_xy(
                t, x, y, acc,
                acceleration_noise_density_m_s1p5=
                    acceleration_noise_density_m_s1p5,
            )
            total_distance_m += float(
                np.hypot(np.diff(xs), np.diff(ys)).sum()
            )
            total_smoothed_ms += block_ms
            n_smoothed_blocks += 1
            n_smoothed_fixes += len(t)
        except Exception:
            n_unsmoothed_blocks += 1

    return {
        "path_distance_smooth_obs_m": (
            total_distance_m if n_smoothed_blocks else np.nan
        ),
        "smoothing_coverage_fraction": (
            total_smoothed_ms / total_supported_ms
            if total_supported_ms > 0 else np.nan
        ),
        "n_supported_blocks": int(len(blocks)),
        "n_smoothed_blocks": int(n_smoothed_blocks),
        "n_unsmoothed_blocks": int(n_unsmoothed_blocks),
        "n_smoothed_fixes": int(n_smoothed_fixes),
    }


def add_smoothed_trip_path_distances(
    edges: pd.DataFrame,
    trips: pd.DataFrame,
    *,
    acceleration_noise_density_m_s1p5: float = 1.0,
) -> pd.DataFrame:
    out = trips.copy()
    fields = [
        "path_distance_smooth_obs_m",
        "smoothing_coverage_fraction",
        "n_supported_blocks",
        "n_smoothed_blocks",
        "n_unsmoothed_blocks",
        "n_smoothed_fixes",
    ]
    if out.empty:
        for c in fields:
            out[c] = pd.Series(dtype=float)
        return out

    metrics = []
    for trip in out.itertuples(index=False):
        metrics.append(
            compute_smoothed_trip_path_distance(
                edges,
                trip_start_ms=int(trip.trip_start_ms),
                trip_end_ms=int(trip.trip_end_ms),
                acceleration_noise_density_m_s1p5=
                    acceleration_noise_density_m_s1p5,
            )
        )

    m = pd.DataFrame(metrics, index=out.index)
    for c in fields:
        out[c] = m[c]
    return out
