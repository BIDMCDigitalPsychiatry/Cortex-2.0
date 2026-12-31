"""What is known of GPS days and windows, and the tables made from the stages.

A day has one state (:data:`DAY_STATES`), which says how far its recording goes:
from no source to supported time. The states map to the words that all sensors
share (``quality/common_fields.py``); the detailed reasons stay beside them.

Support is that of the GPS rule alone: two consecutive fixes of one UTC day at
most ``support.max_gap_ms`` apart. GPS has no justified cadence, so no reading is
expected, no bin is occupied and no time is estimated.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from cortex2_engine.features import gps_windows as features
from cortex2_engine.features.gps_windows import DayWork, Trips
from cortex2_engine.quality.common_fields import (
    account,
    account_words,
    common_windows,
    count_words,
    declared_availability,
)
from cortex2_engine.quality.gps_config import WEEKLY, GPSConfig
from cortex2_engine.quality.gps_requests import DAY_MS, WINDOW_OFFSETS
from cortex2_engine.quality.gps_tables import (
    EPISODE_KEYS,
    SPATIAL_STATUSES,
    TABLES,
    conform,
    table_of,
)
from cortex2_engine.windows.intervals import (
    SUPPORTED,
    UNSUPPORTED,
    IntervalClass,
    IntervalPolicy,
)
from cortex2_engine.windows.pooling import range_sums, whole_bins

INTERVAL_VERSION = "gps-support-1"
#: Row counts of one reading, in the order of a row's way.
READING = (
    "n_files_failed_on_read",
    "rows_read",
    "rows_without_time",
    "rows_outside_episode",
    "rows_outside_requested_days",
    "rows_on_requested_days",
)
#: State of a day -> common category, from the most to the least that is known.
#: The state of a window is the first one that any of its days has.
DAY_STATES: Mapping[str, str] = {
    "supported": "included",
    "no_supported_interval": "unsupported_time",
    "single_fix": "unsupported_time",
    "no_valid_fix": "invalid_observation",
    "no_fix": "no_observation",
    # Another file of the source could not be read, so this is no finding.
    "no_fix_in_readable_files": "failed_read",
    "source_empty": "no_observation",
    "source_unreadable": "failed_read",
    "no_source_file": "no_source",
}
#: States in which nothing was read: counts are unknown, not zero.
WITHOUT_SOURCE = ("source_unreadable", "no_source_file")
FIX_CATEGORIES: Mapping[str, str] = {
    "kept": "included",
    features.KEPT_OUT_OF_RANGE: "included",
    features.EXACT_REPEAT: "duplicate",
    "duplicate_timestamp": "duplicate",
    "missing_field": "invalid_observation",
    "invalid_lat_lon": "invalid_observation",
    "nonpositive_accuracy": "invalid_observation",
    "accuracy_above_max": "ineligible",
}
COVERAGE_CATEGORIES: Mapping[str, str] = {
    "eligible": "included",
    "insufficient_supported_time": "unsupported_time",
    "no_assigned_place_time": "not_computable",
}
#: Measures of a day that do not depend on the window it is looked at from.
_DAY_MEASURES = (
    "supported_displacement_distance_m",
    "supported_radius_of_gyration_m",
    "shared_location_entropy_nats",
)
_PLACE_MEASURES = (
    "location_entropy_nats",
    "effective_number_places",
    "dominant_place_fraction",
)
_WINDOW_MEASURES = (
    "location_entropy_mean",
    "effective_places_mean",
    "dominant_place_fraction_mean",
    "displacement_distance_mean_m",
    "radius_of_gyration_mean_m",
    "pooled_location_entropy_nats",
    "pooled_eligible_location_entropy_nats",
    "trip_count_obs_weekly",
    "trip_path_length_obs_weekly_m",
)


def interval_policy(max_gap_ms: int) -> IntervalPolicy:
    """A pair up to ``max_gap_ms`` apart supports its time; a longer one none."""
    return IntervalPolicy(
        f"{INTERVAL_VERSION}:{max_gap_ms}",
        (
            IntervalClass("within_limit", SUPPORTED),
            IntervalClass("recording_gap", UNSUPPORTED, "gap_above_limit", True, False),
        ),
        lambda pairs: (pairs.elapsed_ms > max_gap_ms).astype(np.int64),
    )


# States -------------------------------------------------------------------------------


def source_state(records: pd.DataFrame, n_missing: int = 0, n_failed: int = 0) -> str:
    """What the files of a source can say.

    Args:
        records: Its inventory.
        n_missing: Files that are named elsewhere and are gone.
        n_failed: Files listed as readable that then could not be read.
    """
    count = records["file_state"].value_counts()
    n_bad = int(count.get("unreadable", 0)) + n_missing + n_failed
    if int(count.get("readable", 0)) > n_failed:
        return "partly_readable" if n_bad else "readable"
    if n_bad:
        return "source_unreadable"
    return "source_empty" if len(records) else "no_source_file"


def day_state(work: DayWork, source: str) -> str:
    """The state of one day; ``source`` is that of :func:`source_state`."""
    if work.n_times:
        if work.row["n_supported_edges"]:
            return "supported"
        if work.row["n_intervals"]:
            return "no_supported_interval"
        return "single_fix" if len(work.times) else "no_valid_fix"
    if source == "readable":
        return "no_fix"
    return "no_fix_in_readable_files" if source == "partly_readable" else source


def boundary_status(start_ms: int, end_ms: int, bounds) -> str:
    """Relation of a period to the declared interval of its source."""
    status, _ = declared_availability(np.array([start_ms]), np.array([end_ms]), *bounds)
    return str(status[0])


def allocation_row(trips: Trips, support: Mapping[str, float]) -> dict[str, Any]:
    """What becomes of a window's trips when allocation dates meet UTC dates.

    Args:
        trips: The trips by date of the allocation calendar.
        support: UTC date of the window -> supported time.
    """
    inside = {d: v for d, v in trips.daily.items() if d in support}
    outside = [v for d, v in trips.daily.items() if d not in support]

    def length(values) -> float:
        found = [v["trip_path_length_obs_m"] for v in values]
        return float(pd.Series(found, dtype="float64").sum(min_count=1))

    n_inside = int(sum(v["trip_count_obs"] for v in inside.values()))
    return {
        "n_trips": trips.n,
        "n_trips_in_window": n_inside,
        "n_trips_outside_window": int(sum(v["trip_count_obs"] for v in outside)),
        "n_dates_outside_window": len(outside),
        "n_dates_without_support": sum(not support[d] > 0 for d in inside),
        "path_length_m": trips.path_m,
        "path_length_in_window_m": length(inside.values()),
        "path_length_outside_window_m": length(outside),
    }


# Feature tables -----------------------------------------------------------------------


def _plain(table: pd.DataFrame) -> pd.DataFrame:
    """Words as text and counts with nulls as floats, for joins and means."""
    out = {}
    for name, column in table.items():
        if isinstance(column.dtype, pd.CategoricalDtype):
            column = column.astype(object).where(column.notna(), None)
        elif column.dtype == "Int64":
            column = column.astype("float64")
        out[name] = column
    return pd.DataFrame(out)


def _only(table: pd.DataFrame, *drop: str) -> pd.DataFrame:
    return table.drop(columns=[*EPISODE_KEYS, *drop], errors="ignore")


def _window_days(config, keys, source_id, windows, days, saved) -> pd.DataFrame:
    """One row for each window and date."""
    rows = days[["window_id", "date", "window_day"]].merge(
        windows[["window_id", "cohort", "assessment_date"]],
        on="window_id",
        validate="many_to_one",
    )
    for name, on in (
        ("day_places", ["window_id", "date"]),
        ("day_trips", ["window_id", "date"]),
        ("day_shared", ["date"]),
        ("source_days", ["date"]),
    ):
        part = _only(saved[name])
        # The supported time of a day is in two of them, and is the same.
        part = part.drop(columns=[c for c in part if c in rows and c not in on])
        how = "one_to_one" if len(on) == 2 else "many_to_one"
        n = len(rows)
        rows = rows.merge(part, on=on, how="inner", validate=how)
        if len(rows) != n:
            raise RuntimeError(f"{name} lacks a requested day.")
    rows = rows.rename(
        columns={"window_id": "clinical_window_id", "n_places": "places_of_window"}
    )
    rows = rows.assign(
        **keys,
        mindlamp_uid=source_id,
        compatibility_multiplier=config.places.compatibility_multiplier,
        n_window_place_candidates=rows["places_of_window"],
        has_raw_gps=rows["n_raw_rows"] > 0,
        feature_day_usable=features.day_is_usable(rows),
    )
    return rows.sort_values(
        ["assessment_date", "clinical_window_id", "window_day"], ignore_index=True
    )


def _weekly(config, keys, source_id, windows, days, saved) -> dict[str, pd.DataFrame]:
    rows = _window_days(config, keys, source_id, windows, days, saved)
    weekly = features.weekly_table(rows, _only(saved["window_shared"]))
    scores = windows.rename(columns={"window_id": "clinical_window_id"})
    weekly = weekly.merge(
        scores[["clinical_window_id", "depression_score", "anxiety_score"]],
        on="clinical_window_id",
        how="left",
        validate="one_to_one",
    )
    weekly = weekly.assign(**keys)
    return {
        "window_days": rows[list(TABLES["window_days"])],
        "windows": weekly[list(TABLES["windows"])],
    }


def _daily(config, keys, source_id, windows, days, saved) -> dict[str, pd.DataFrame]:
    """One row for each date of the survey.

    A step that a day did not reach leaves its fields null, also where a count
    of ``source_days`` is zero: the older table says it in this way.
    """
    rows = windows.rename(columns={"window_id": "date"})
    for name in ("source_days", "day_places", "day_shared"):
        part = _only(saved[name], "window_id", "day_state")
        part = part.drop(columns=[c for c in part if c in rows and c != "date"])
        rows = rows.merge(part, on="date", how="left", validate="one_to_one")
    seen = _only(saved["day_observability"])
    rows = rows.merge(seen, on="date", how="left", validate="one_to_one")
    raw, pairs = rows["n_raw_rows"] > 0, rows["n_intervals"] > 0
    ok = rows["n_supported_edges"] > 0
    status = np.select(
        [~raw, ~pairs, ~ok],
        ["no_raw_gps", "no_intervals", "no_supported_intervals"],
        "ok",
    )
    spatial = [{} if t is None else json.loads(t) for t in rows["spatial_counts"]]
    unknown = {word for counts in spatial for word in counts} - set(SPATIAL_STATUSES)
    if unknown:
        raise ValueError(f"Unknown spatial statuses: {sorted(unknown)}")
    rows = rows.assign(
        **keys,
        mindlamp_uid=source_id,
        n_raw_gps_points=rows["n_raw_rows"],
        has_raw_gps=raw,
        n_gps_intervals=rows["n_intervals"].where(raw),
        n_supported_intervals=rows["n_supported_edges"].where(pairs),
        supported_duration_ms=rows["supported_duration_ms"].where(pairs),
        supported_fraction_of_day=rows["supported_fraction_of_day"].where(pairs),
        **{
            f"n_spatial_{word}": pd.array([c.get(word) for c in spatial], "Int64")
            for word in SPATIAL_STATUSES
        },
        n_anchor_location_episodes=rows["n_stays"],
        n_place_candidates_model=rows["n_places"],
        gps_feature_status=status,
    )
    location = [c for c in TABLES["day_places"] if c in TABLES["ema_days"]]
    location = [c for c in location if c not in (*EPISODE_KEYS, "date")]
    location.remove("supported_duration_ms")
    for name in (*features.MOBILITY, *location, "n_place_candidates_model"):
        rows[name] = rows[name].where(ok)
    return {"ema_days": rows[list(TABLES["ema_days"])]}


# Common fields ------------------------------------------------------------------------


def _sums_of_members(
    starts: np.ndarray, values: Mapping[str, np.ndarray], days: pd.DataFrame
) -> pd.DataFrame:
    """Sums over exactly the days that each window has.

    A partial window may miss a date in its middle that another window has, so
    each run of neighbouring days is one range of whole day bins.

    Args:
        starts: Sorted starts of the days with a row.
        values: Field -> one figure for each of them.
        days: ``window_id`` and ``start_ms``.
    """
    days = days.sort_values(["window_id", "start_ms"])
    start = days["start_ms"].to_numpy(np.int64)
    window = days["window_id"].to_numpy(object)
    new = np.ones(len(days), dtype=bool)
    new[1:] = (window[1:] != window[:-1]) | (start[1:] != start[:-1] + DAY_MS)
    first = np.flatnonzero(new)
    last = np.append(first[1:], len(days)) - 1
    a, b, n_inside, _ = whole_bins(starts, start[first], start[last] + DAY_MS, DAY_MS)
    if not np.array_equal(b - a, n_inside):
        raise RuntimeError("A requested day has no row.")
    runs = pd.DataFrame(
        {
            "window_id": window[first],
            "n_days": n_inside,
            **{name: range_sums(v, a, b) for name, v in values.items()},
        }
    )
    return runs.groupby("window_id").sum()


def _common(config, keys, windows, days, saved, tables, bounds) -> pd.DataFrame:
    """The fields of all sensors, for every UTC day and every clinical window."""
    own = saved["source_days"]
    start, end = (own[c].to_numpy(np.int64) for c in ("start_ms", "end_ms"))
    state = own["day_state"].astype(str).to_numpy(object)
    known = ~np.isin(state, WITHOUT_SOURCE)
    status, available = declared_availability(start, end, *bounds)
    measured = own[["date", *_DAY_MEASURES[:2]]].merge(
        saved["day_shared"][["date", _DAY_MEASURES[2]]], on="date", validate="1:1"
    )
    names = _DAY_MEASURES
    if config.workflow != WEEKLY:
        names = (*names, *_PLACE_MEASURES)
        measured = measured.merge(
            tables["ema_days"][["date", *_PLACE_MEASURES]], on="date", validate="1:1"
        )
    by_day = {
        "supported_ms": own["supported_duration_ms"].to_numpy(np.float64),
        "n_observed": own["n_observed_times"].fillna(0).to_numpy(np.float64),
        "n_valid": own["n_valid_times"].fillna(0).to_numpy(np.float64),
    }

    def fields(figures: Mapping[str, np.ndarray], known: np.ndarray, **more):
        """Counts and times, unknown where no source was read."""
        return common_windows(
            **{
                name: pd.array(np.where(known, v, np.nan), dtype="Int64")
                for name, v in figures.items()
            },
            state_categories=DAY_STATES,
            credits_time=True,
            **more,
        )

    parts = [
        fields(
            {**by_day, "assessed_ms": end - start},
            known,
            requested_ms=end - start,
            is_partial=np.zeros(len(own), dtype=bool),
            source_status=status,
            source_available_ms=available,
            sensor_state=state,
            n_measures=len(names),
            n_measures_computable=measured[list(names)].notna().sum(axis=1).to_numpy(),
        ).assign(resolution="utc_day", window_id=own["date"].astype(str).to_numpy())
    ]
    parts[0]["start_ms"], parts[0]["end_ms"] = start, end
    if config.workflow == WEEKLY:
        rank = {word: i for i, word in enumerate(DAY_STATES)}
        values = {**by_day, "known": known.astype(float)}
        if bounds != (None, None):
            values["available"] = available.to_numpy(np.float64)
        total = _sums_of_members(start, values, days)
        spans = days.groupby("window_id")["start_ms"].agg(["min", "max"])
        of_day = pd.Series([rank[w] for w in state], index=start)
        best = days.assign(rank=days["start_ms"].map(of_day))
        best = best.groupby("window_id")["rank"].min()
        order = windows["window_id"].tolist()
        total, spans, best = (t.loc[order] for t in (total, spans, best))
        low = spans["min"].to_numpy(np.int64)
        high = spans["max"].to_numpy(np.int64) + DAY_MS
        status, available = declared_availability(low, high, *bounds)
        if "available" in total:
            available = total["available"].to_numpy().astype(np.int64)
        requested = total["n_days"].to_numpy(np.int64) * DAY_MS
        weekly = tables["windows"].set_index("clinical_window_id")
        weekly = weekly.set_axis(weekly.index.astype(str)).loc[order]
        window = fields(
            {
                **{name: total[name].to_numpy() for name in by_day},
                "assessed_ms": requested,
            },
            total["known"].to_numpy() > 0,
            requested_ms=requested,
            is_partial=total["n_days"].to_numpy() < len(WINDOW_OFFSETS),
            source_status=status,
            source_available_ms=available,
            sensor_state=np.array(list(DAY_STATES), dtype=object)[best.to_numpy()],
            n_measures=len(_WINDOW_MEASURES),
            n_measures_computable=weekly[list(_WINDOW_MEASURES)]
            .notna()
            .sum(axis=1)
            .to_numpy(),
        ).assign(resolution="clinical_window", window_id=order)
        window["start_ms"], window["end_ms"] = low, high
        parts.append(window)
    return pd.concat(parts, ignore_index=True).assign(**keys)


def _words(population, words, states, mapping, **where) -> list[dict]:
    """Accounts one word for each window. Without a fix it is no observation."""
    words = pd.Series(np.asarray(words, dtype=object))
    empty = pd.Series(np.asarray(states, dtype=object)).map(DAY_STATES)
    empty = words[empty.isin(["no_observation", "no_source", "failed_read"])]
    return account_words(
        population,
        "windows",
        count_words(words).get((), {}),
        len(words),
        mapping,
        unobserved=count_words(empty).get((), {}) if len(empty) else {},
        **where,
    )


def _accounts(config, saved, tables, common) -> list[dict]:
    """Where every row, fix, pair, day, window and trip of a period went."""
    reading = saved["reading"].iloc[0]
    n = {name: int(reading[name]) for name in READING}
    rows = account(
        "source_rows",
        "rows",
        n["rows_read"],
        [
            ("included", "on_requested_day", n["rows_on_requested_days"]),
            ("unusable_time", "no_time", n["rows_without_time"]),
            ("outside_request", "outside_episode", n["rows_outside_episode"]),
            (
                "outside_request",
                "outside_requested_days",
                n["rows_outside_requested_days"],
            ),
        ],
    )
    own = saved["source_days"]
    rows += account(
        "gps_fixes",
        "rows",
        n["rows_on_requested_days"],
        [(kind, w, int(own[f"n_{w}"].sum())) for w, kind in FIX_CATEGORIES.items()],
    )
    pairs = saved["day_intervals"].groupby("interval_class", observed=True)
    pairs = pairs["n_intervals"].sum().to_dict()
    rows += account(
        "fix_pairs",
        "pairs",
        int(own["n_intervals"].sum()),
        [
            ("included", "within_limit", int(pairs.get("within_limit", 0))),
            ("unsupported_time", "recording_gap", int(pairs.get("recording_gap", 0))),
        ],
    )
    for resolution in common["resolution"].unique():
        states = common.loc[common["resolution"] == resolution, "sensor_state"]
        rows += account_words(
            "window_state",
            "windows",
            count_words(states)[()],
            len(states),
            DAY_STATES,
            resolution=resolution,
        )
    states = own["day_state"].astype(str)
    rows += _words(
        "reference_entropy",
        saved["day_shared"]["shared_entropy_coverage_status"].astype(str),
        states,
        COVERAGE_CATEGORIES,
        resolution="utc_day",
        rule="min_daily_supported_ms",
    )
    if config.workflow != WEEKLY:
        return rows
    days = tables["window_days"]
    states = days["date"].map(dict(zip(own["date"].astype(str), states, strict=True)))
    mapping = {**DAY_STATES, "usable": "included", "no_place": "not_computable"}
    rows += _words(
        "window_day_features",
        np.where(
            days["feature_day_usable"],
            "usable",
            np.where(states == "supported", "no_place", states),
        ),
        states,
        mapping,
        resolution="window_day",
        rule="feature_day_usable",
    )
    count = days["trip_count_obs"]
    with_trip = days["trip_allocation_proxy_method"].ne("no_trips")
    word = np.select(
        [
            with_trip & (days["supported_duration_ms"] > 0),
            with_trip,
            count.notna(),
            states == "supported",
        ],
        ["trip", "trip_on_day_without_support", "verified_no_trip", "no_place"],
        states,
    )
    kept = ("trip", "trip_on_day_without_support", "verified_no_trip")
    rows += _words(
        "trip_days",
        word,
        states,
        {**mapping, **dict.fromkeys(kept, "included")},
        resolution="window_day",
        measure_id="trip_count_obs",
    )
    trips = saved["trip_allocation"]
    rows += account(
        "trips",
        "trips",
        int(trips["n_trips"].sum()),
        [
            ("included", "departs_in_window", int(trips["n_trips_in_window"].sum())),
            (
                "outside_request",
                "allocated_outside_window",
                int(trips["n_trips_outside_window"].sum()),
            ),
        ],
        resolution="clinical_window",
    )
    return rows


def feature_tables(
    config: GPSConfig,
    keys: Mapping[str, str],
    source_id: str,
    windows: pd.DataFrame,
    days: pd.DataFrame,
    saved: Mapping[str, pd.DataFrame],
    bounds: tuple[int | None, int | None],
) -> dict[str, pd.DataFrame]:
    """The feature tables of one period, with the common fields and accounts.

    Args:
        windows, days: What the period was asked for.
        saved: Tables of the stages before.
        bounds: Declared interval of the source; None where unknown.
    """
    saved = {name: _plain(table) for name, table in saved.items()}
    make = _weekly if config.workflow == WEEKLY else _daily
    tables = make(config, dict(keys), source_id, windows, days, saved)
    common = _common(config, keys, windows, days, saved, tables, bounds)
    rows = [{**keys, **row} for row in _accounts(config, saved, tables, common)]
    out = {name: conform(table, name) for name, table in tables.items()}
    out["common_window"] = conform(common, "common_window")
    out["common_accounting"] = table_of(rows, "common_accounting")
    return out
