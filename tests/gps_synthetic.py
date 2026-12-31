"""Made-up GPS exports for the GPS route tests. No person and no real place.

Everything lies around 10 N, 30 W, in the open Atlantic. The recording has, on
purpose: overlapping assessments, split and overlapping files, rows out of order,
exact and conflicting repeats, invalid fixes, gaps just below, at and above the
limit, days without data, a single fix, trips over UTC midnight, over local
midnight and over the edge of a window, both clock changes, a jump that is too
fast, a person with one stay and no trip, and one without a fix in the window.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

DAY_MS = 86_400_000
#: Participant -> source. The names are no real identifiers.
PEOPLE = {"syn-a": "s1", "syn-b": "s2", "syn-c": "s3", "syn-d": "s4", "syn-e": "s5"}
HOME, WORK, SHOP, FAR = (10.0, -30.0), (10.03, -30.01), (10.004, -29.98), (10.2, -30.3)
COLUMNS = ("timestamp", "latitude", "longitude", "accuracy")
ASSESSMENTS = {
    "syn-a": ("2025-03-10", "2025-03-13"),
    "syn-b": ("2025-11-03",),
    "syn-c": ("2025-11-04",),
    "syn-d": ("2025-06-10",),
    "syn-e": ("2025-07-15",),
}
#: Participant -> dates of the daily survey.
EMA_DATES = {
    "syn-a": [f"2025-03-{d:02d}" for d in range(4, 14)],
    "syn-b": ["2025-11-01", "2025-11-02"],
    "syn-c": ["2025-11-01", "2025-11-02", "2025-11-03"],
    "syn-d": ["2025-06-09"],
    "syn-e": [],
}


def ms(text: str) -> int:
    """UTC time as milliseconds."""
    return int(pd.Timestamp(text, tz="UTC").timestamp() * 1000)


def _wave(t: np.ndarray, k: float) -> np.ndarray:
    """A bounded wobble that needs no random numbers."""
    return np.sin(t / 1000.0 * k) * np.cos(t / 7000.0 * k + 1.0)


def path(start: str, end: str, a, b=None, step_s: float = 50) -> pd.DataFrame:
    """Fixes from ``start`` to before ``end``: at ``a``, or on the way to ``b``."""
    b = a if b is None else b
    t0, t1 = ms(start), ms(end)
    t = np.arange(t0, t1, int(step_s * 1000), dtype=np.int64)
    part = (t - t0) / (t1 - t0)
    bend = np.sin(part * np.pi) * (0.0 if a == b else 0.004)
    return pd.DataFrame(
        {
            "timestamp": t,
            "latitude": np.round(
                a[0] + (b[0] - a[0]) * part + bend + 3e-5 * _wave(t, 0.013), 7
            ),
            "longitude": np.round(
                a[1] + (b[1] - a[1]) * part + 3e-5 * _wave(t, 0.017), 7
            ),
            "accuracy": np.round(8 + 4 * _wave(t, 0.011), 3),
        }
    )


def _travel(day: str, legs, step_s: float = 50) -> pd.DataFrame:
    """Joins legs ``(start, end, from[, to])`` of one or more days."""
    return pd.concat(
        [path(f"{day} {s}" if len(s) < 9 else s, e if len(e) > 8 else f"{day} {e}", *p,
              step_s=step_s) for s, e, *p in legs],
        ignore_index=True,
    )  # fmt: skip


def _awkward_day(day: str) -> pd.DataFrame:
    """Gaps around the limit, invalid fixes and repeats, seven hours at home."""
    base = path(f"{day} 01:00", f"{day} 08:00", HOME)
    t = base["timestamp"].iloc[-1]
    edges = []
    for gap in (59_999, 60_000, 60_001, 30_000):
        t += gap
        edges.append((t, *HOME, 9.0))
    more = pd.DataFrame(edges, columns=list(COLUMNS))
    at = base["timestamp"]
    bad = pd.DataFrame(
        [
            (at[10] + 1_000, 95.0, -30.0, 5.0),
            (at[11] + 1_000, 10.0, -190.0, 5.0),
            (at[12] + 1_000, 10.0, -30.0, 0.0),
            (at[13] + 1_000, 10.0, -30.0, -3.0),
            (at[14] + 1_000, np.nan, -30.0, 5.0),
            (at[15] + 1_000, 10.0, -30.0, np.nan),
            (np.nan, 10.0, -30.0, 5.0),
            (at[20], 10.001, -30.001, 6.0),  # another fix at a known time
            tuple(base.iloc[21]),  # the same fix once more
            (at[30] - 20_000, 95.0, -30.0, 5.0),  # invalid, then valid at one time
            (at[30] - 20_000, 10.00001, -30.00001, 7.0),
        ],
        columns=list(COLUMNS),
    )
    return pd.concat([base, more, bad], ignore_index=True)


def recordings() -> dict[str, list[pd.DataFrame]]:
    """Source -> its export files, in export order."""
    a1 = pd.concat(
        [
            # On the way when the first window begins.
            path("2025-03-03 23:40", "2025-03-04 00:20", SHOP, HOME),
            _travel(
                "2025-03-04",
                [
                    ("00:20", "02:00", HOME),
                    ("02:00", "02:30", HOME, SHOP),  # local date: the day before
                    ("02:30", "03:30", SHOP),
                    ("03:30", "03:50", SHOP, HOME),
                    ("03:50", "10:00", HOME),
                    ("10:00", "10:40", HOME, WORK),
                    ("10:40", "14:00", WORK),
                ],
            ),
            _travel(
                "2025-03-05",
                [
                    ("00:00", "04:45", WORK),
                    ("04:45", "05:15", WORK, HOME),  # over local midnight (EST)
                    ("05:15", "11:00", HOME),
                ],
            ),
        ],
        ignore_index=True,
    )
    a2 = _awkward_day("2025-03-06")
    a3 = pd.concat(
        [
            path("2025-03-08 12:00", "2025-03-08 12:00:01", HOME),  # one fix
            _travel(
                "2025-03-09",
                [
                    ("03:00", "04:50", HOME),
                    ("04:50", "05:10", HOME, SHOP),  # over local midnight
                    ("05:10", "06:50", SHOP),
                    ("06:50", "07:10", SHOP, HOME),  # over the lost hour
                    ("07:10", "12:00", HOME),
                    ("12:00", "12:25", HOME, HOME),
                ],
            ),
            _travel(
                "2025-03-10",
                [
                    ("16:00", "23:50", HOME),
                    ("23:50", "2025-03-11 00:10", HOME, WORK),  # over UTC midnight
                    ("2025-03-11 00:10", "2025-03-11 03:00", WORK),
                    ("2025-03-11 03:00", "2025-03-11 03:30", WORK, HOME),
                    ("2025-03-11 03:30", "2025-03-11 12:00", HOME),
                ],
            ),
            path("2025-03-12 08:00", "2025-03-12 14:00", HOME, step_s=120),  # all gaps
            path("2025-03-13 08:00", "2025-03-13 09:00", SHOP),  # too little support
        ],
        ignore_index=True,
    )
    # The second file repeats the end of the first and is partly in reverse order.
    a2 = pd.concat([a1.tail(40), a2.iloc[::-1]], ignore_index=True)
    b = pd.concat(
        [
            path(f"2025-{m}-{d} 02:00", f"2025-{m}-{d} 10:30", HOME)
            for m, d in (("10", "28"), ("10", "30"), ("11", "01"), ("11", "02"))
        ],
        ignore_index=True,
    )
    c = pd.concat(
        [
            _travel(
                "2025-11-01",
                [
                    ("16:00", "2025-11-02 03:50", HOME),
                    (
                        "2025-11-02 03:50",
                        "2025-11-02 04:15",
                        HOME,
                        WORK,
                    ),  # EDT midnight
                    ("2025-11-02 04:15", "2025-11-02 05:50", WORK),
                    ("2025-11-02 05:50", "2025-11-02 06:20", WORK, SHOP),  # hour twice
                    ("2025-11-02 06:20", "2025-11-02 09:00", SHOP),
                ],
            ),
            _travel(
                "2025-11-03",
                [
                    ("02:00", "04:40", HOME),
                    ("04:40", "05:20", HOME, FAR),  # over local midnight (EST)
                    ("05:20", "07:00", FAR),
                    ("07:00", "07:30", FAR, HOME),
                    ("07:30", "09:00", HOME),
                ],
            ),
        ],
        ignore_index=True,
    )
    jump = c.index[(c["timestamp"] >= ms("2025-11-03 07:15"))][0]
    c.loc[jump, ["latitude", "longitude"]] = (12.0, -28.0)  # faster than 1000 km/h
    d = path("2025-05-01 08:00", "2025-05-01 09:00", HOME)  # long before the window
    e = path("2025-07-14 09:00", "2025-07-14 17:00", HOME)  # one stay, no trip
    cut = len(b) // 2
    return {
        "s1": [a1, a2, a3],
        "s2": [b.iloc[:cut], b.iloc[cut:]],
        "s3": [c],
        "s4": [d],
        "s5": [e],
    }


def _moved(table: pd.DataFrame, every: int, **by: float) -> pd.DataFrame:
    """Every so many rows once more: the same times at another place."""
    return table.iloc[::every].assign(**{k: table[k] + v for k, v in by.items()})


def _review(files: dict[str, list[pd.DataFrame]]) -> None:
    """The case of the review: conflicts at the end of the second file of s2."""
    last = files["s2"][1].reset_index(drop=True)
    more = _moved(last, 20, latitude=0.008)
    files["s2"][1] = pd.concat([last, more], ignore_index=True)


def _broad(files: dict[str, list[pd.DataFrame]]) -> None:
    """Conflicts within and across files, at many places, some in triples."""
    first, last = files["s1"][0], files["s1"][2]
    more = _moved(first, 7, longitude=0.006)
    again = _moved(first, 21, longitude=-0.004)
    files["s1"][2] = pd.concat([more, last, again], ignore_index=True)
    whole = pd.concat(files["s2"], ignore_index=True)
    files["s2"][0] = pd.concat(
        [_moved(whole, 11, latitude=0.008), files["s2"][0]], ignore_index=True
    )
    only = files["s3"][0]
    more = _moved(only, 9, latitude=0.005)
    more.loc[more.index[::4], "latitude"] = 95.0  # and some that no place has
    more.loc[more.index[1::4], "accuracy"] = np.nan
    files["s3"][0] = pd.concat([only.iloc[::-1], more], ignore_index=True)


#: Case -> what it does to the files, and other dates of the daily survey. The
#: broad one asks for 28 October and 1 November and has fixes between them.
CONFLICTS = {
    "review": (_review, {}),
    "broad": (_broad, {"syn-b": ["2025-10-28", "2025-11-01", "2025-11-02"]}),
}


@contextmanager
def conflicts(case: str) -> Iterator[None]:
    """Everything here is made with different fixes at the same times."""
    change, dates = CONFLICTS[case]
    here, real, before = globals(), recordings, dict(EMA_DATES)

    def changed():
        files = real()
        change(files)
        return files

    here["recordings"] = changed
    EMA_DATES.update(dates)
    try:
        yield
    finally:
        here["recordings"] = real
        EMA_DATES.update(before)


def write_exports(folder: Path) -> pd.DataFrame:
    """Writes the export files and returns the study's file inventory."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for source, files in recordings().items():
        for n, table in enumerate(files, 1):
            name = folder / f"gps_{source}_{n}.csv"
            text = table.astype({"timestamp": "Int64"}).assign(altitude=0.0)
            text.to_csv(name, index=False)
            rows.append(
                {
                    "source_participant_id": source,
                    "source_file": str(name),
                    "scan_status": "ok",
                    "min_timestamp_ms": int(table["timestamp"].min()),
                    "max_timestamp_ms": int(table["timestamp"].max()),
                }
            )
    return pd.DataFrame(rows)


def participant_map() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "participant_id": list(PEOPLE),
            "source_participant_id": list(PEOPLE.values()),
        }
    )


def survey() -> pd.DataFrame:
    """Weekly questionnaires, one row per item, as the study exports them."""
    rows = []
    for person, dates in ASSESSMENTS.items():
        for k, date in enumerate(dates):
            for name, items, hour in (
                ("Weekly Depression Survey", 9, 15),
                ("Weekly Anxiety Survey", 7, 16),
            ):
                if person == "syn-b" and items == 7:
                    items = 6  # one answer is missing: no score
                stamp = ms(f"{date} {hour}:00")
                for item in range(items):
                    rows.append(
                        {
                            "participant_id": PEOPLE[person],
                            "activity_name": name,
                            "timestamp": stamp,
                            "datetime": pd.Timestamp(stamp, unit="ms").isoformat(),
                            "question": f"q{item}",
                            "value": str((item + k) % 4),
                        }
                    )
                rows.append({**rows[-1], "question": "difficulty", "value": "Somewhat"})
    return pd.DataFrame(rows)


def ema() -> pd.DataFrame:
    """Daily survey. One date is there twice; the first row counts."""
    rows = []
    for person, dates in EMA_DATES.items():
        for k, date in enumerate(dates):
            rows.append(
                {
                    "cortex_participant_id": person,
                    "date": date,
                    "anxiety": k % 4,
                    "mood": 3.5 - (k % 3),
                    "daily_function": np.nan if k == 1 else k,
                }
            )
    rows.append({**rows[0], "anxiety": 9})
    return pd.DataFrame(rows).sample(frac=1, random_state=3).sort_values(
        "anxiety", kind="stable", ignore_index=True
    )  # fmt: skip


def requested_dates(person: str, workflow: str) -> list[str]:
    """UTC dates that one workflow asks for."""
    if workflow == "daily":
        return sorted(set(EMA_DATES[person]))
    days = set()
    for date in ASSESSMENTS[person]:
        end = pd.Timestamp(date)
        dates = pd.date_range(end - pd.Timedelta(days=6), end)
        days |= set(dates.strftime("%Y-%m-%d"))
    return sorted(days)


def write_references(folder: Path) -> Path:
    """Place references of every person, made by the workflow script itself.

    The script reads two caches of points; they are written beside ``folder`` for
    that moment. ``syn-d`` has no fix and gets an empty reference, on demand.
    """
    import runpy
    import tempfile

    script = (
        Path(__file__).parent.parent / "workflows/build_gps_shared_place_reference.py"
    )
    program = runpy.run_path(str(script))
    build = program["build"]
    use = build.__globals__
    columns = ["timestamp", "latitude", "longitude", "accuracy"]
    with tempfile.TemporaryDirectory() as work:
        paths = []
        for name, workflow in (
            ("gps_clinical_weekly_raw_points.parquet", "weekly"),
            ("daily_ema_gps_raw_points.parquet", "daily"),
        ):
            parts = []
            for person, source in PEOPLE.items():
                table = pd.concat(recordings()[source])[columns]
                table = table[table["timestamp"].notna()]
                table = table.astype({"timestamp": "int64"})
                stamp = pd.to_datetime(table["timestamp"], unit="ms", utc=True)
                table = table.assign(
                    date=stamp.dt.strftime("%Y-%m-%d"), participant_id=person
                )
                wanted = requested_dates(person, workflow)
                # Each day in the order of the files, day after day.
                for date in wanted:
                    parts.append(table[table["date"] == date])
            paths.append(Path(work) / name)
            pd.concat(parts, ignore_index=True).to_parquet(paths[-1], index=False)
        asked = [
            {"participant_id": p, "date": d}
            for p in PEOPLE
            for d in requested_dates(p, "weekly")
        ]
        requested, dates = Path(work) / "requested.parquet", Path(work) / "ema.csv"
        pd.DataFrame(asked).to_parquet(requested, index=False)
        ema().to_csv(dates, index=False)
        use.update(SOURCES=tuple(paths), REQUESTED=requested, EMA=dates)
        for person in PEOPLE:
            build(person, 1.0, root=folder, allow_empty=person == "syn-d")
    return folder


def prepare(root: Path) -> Path:
    """Exports, inventory, requests and references of the study under ``root``.

    The exports lie under ``root/raw``, so that a test can see what is opened.
    """
    from cortex2_engine.quality.gps_requests import clinical_windows

    listed = write_exports(root / "raw")
    listed.to_parquet(root / "inventory.parquet", index=False)
    participant_map().to_csv(root / "map.csv", index=False)
    survey().to_csv(root / "survey.csv", index=False)
    ema().to_csv(root / "ema.csv", index=False)
    assessments, days = clinical_windows(
        root / "survey.csv", root / "map.csv", set(PEOPLE.values())
    )
    assessments.to_csv(root / "assessments.csv", index=False)
    days.to_parquet(root / "days.parquet", index=False)
    write_references(root / "references")
    return root


def study_of(root: Path, workflow: str = "weekly", **changes):
    """The inputs of one workflow in a folder of :func:`prepare`."""
    from cortex2_engine.quality.gps_requests import GPSStudy

    own = {
        "weekly": {
            "requests": root / "days.parquet",
            "assessments": root / "assessments.csv",
        },
        "daily": {"requests": root / "ema.csv", "participants": root / "map.csv"},
    }[workflow]
    given = {
        "name": "made-up",
        "references": root / "references",
        "output_dir": root / "out",
        "inventory": root / "inventory.parquet",
        **own,
        **changes,
    }
    return GPSStudy(**given)


def profile_of(workflow: str = "weekly", **sections):
    """A shipped profile. ``section={"name": value}`` changes settings."""
    from cortex2_engine.quality.gps_config import GPSConfig, load_gps_profile

    name = {"weekly": "clinical_weekly_v1", "daily": "daily_ema_v1"}[workflow]
    folder = Path(__file__).parent.parent / "configs" / "gps"
    settings = load_gps_profile(folder / f"{name}.yaml").model_dump()
    for section, values in sections.items():
        settings[section].update(values)
    return GPSConfig.model_validate(settings)
