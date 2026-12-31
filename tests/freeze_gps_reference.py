"""Makes ``tests/reference/gps_reference.json`` with the GPS code as it was before Phase 5.

Run by hand, never by a test; an argument names another output file. It takes ``workflows/`` and ``src/`` from the commit
:data:`COMMIT` with ``git archive``, so nothing of the migrated code is used:

    python tests/freeze_gps_reference.py

``--conflicts`` makes ``gps_conflicts_reference.json`` instead, in the same way from
made-up exports with different fixes at the same times (``gps_synthetic.CONFLICTS``).
Which of them the old daily cache put first depends on an unstable sort, so what it
gave is held for each environment it was made in: run it once in each. It holds the
place references too, since both routes must use the same.

Substitutions, all of them:

* The path root ``/shared/Digital Clinic`` in the scripts becomes a temporary
  folder with made-up input (``gps_synthetic.py``).
* ``CORTEX2_PLACE_REFERENCE_DIR`` points to that folder.
* With pandas 3 only: ``cache_gps_daily_ema_raw.py`` turns dates into milliseconds
  by ``astype("int64") // 1_000_000``, which holds for nanoseconds. Pandas 3 keeps
  dates in another unit, so every day comes out empty. The dates are put into
  nanoseconds first. With pandas 2.2.3 the unchanged script gives the same values.
* Calls of five feature functions are noted (a digest of what they return, and the
  trips with the arguments of their allocation). Their results are passed on as
  they are.
* The old reference builder cannot make a reference for a person without a fix,
  and the old builders stop without one. For that person an empty reference is
  written with the old ``save_reference``.

Not reproduced: the checkpoint runner. It needs
``_gps_clinical_checkpoint_shim/sitecustomize.py``, which is in no commit.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COMMIT = "555bce2"
ROOT_TEXT = "/shared/Digital Clinic"
OUT = HERE / "reference" / "gps_reference.json"
SCRIPTS = (
    "build_gps_clinical_weekly_windows.py",
    "cache_gps_clinical_weekly_raw.py",
    "cache_gps_daily_ema_raw.py",
    "build_gps_shared_place_reference.py",
    "build_gps_clinical_weekly_features.py",
    "build_daily_ema_gps_features.py",
    "run_gps_clinical_weekly_features_checkpointed.py",
)
#: Module -> functions whose results are noted.
WATCHED = {
    "gps_pipeline_qc": ["clean_gps_fixes"],
    "gps_intervals": ["build_gps_intervals"],
    "gps_anchor_episodes": ["build_anchor_compatible_location_episodes"],
    "gps_place_candidates": ["build_place_candidates"],
    "gps_trip_daily_allocation": ["allocate_trips_to_days"],
}
_RUNNER = """
import functools, importlib, json, runpy, sys
import cortex2_engine
if not cortex2_engine.__file__.startswith({code!r}):
    raise SystemExit("another checkout was imported")
sys.path.insert(0, {here!r})
from freeze_gps_reference import WATCHED, noted
notes = {{}}
def watch(module, name):
    real = getattr(module, name)
    @functools.wraps(real)
    def call(*args, **kwargs):
        out = real(*args, **kwargs)
        notes.setdefault(name, []).append(noted(name, args, kwargs, out))
        return out
    setattr(module, name, call)
for module, names in WATCHED.items():
    for name in names:
        watch(importlib.import_module("cortex2_engine.features." + module), name)
sys.argv = {argv!r}
runpy.run_path({script!r}, run_name="__main__")
open({notes!r}, "w").write(json.dumps(notes))
"""


def digest_of(table: pd.DataFrame) -> str:
    """Content of a table: names, order and the exact value of every cell."""
    h = hashlib.sha256(",".join(map(str, table.columns)).encode())
    for name in table.columns:
        h.update(repr([_plain(v) for v in table[name].tolist()]).encode())
    return f"{len(table)}:{h.hexdigest()[:16]}"


def noted(name: str, args, kwargs, out):
    if name == "allocate_trips_to_days":
        trips = args[0]
        return {
            "given": sorted(set(kwargs) - {"edges"}),
            "trips": table_of(trips),
            "allocated": table_of(out),
        }
    return [digest_of(t) for t in (out if isinstance(out, tuple) else (out,))]


def _plain(value):
    if value is None or value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    return value.item() if isinstance(value, np.generic) else value


def table_of(table: pd.DataFrame) -> dict:
    """A table as plain values: columns, dtypes and rows, all in order."""
    return {
        "columns": list(table.columns),
        "dtypes": [str(t) for t in table.dtypes],
        "rows": [
            [_plain(v) for v in row] for row in table.itertuples(index=False, name=None)
        ],
    }


def _read(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def make(work: Path, commit: str = COMMIT) -> dict:
    """Runs the old route in ``work`` and returns what is frozen."""
    work = work.resolve()
    sys.path.insert(0, str(HERE))
    import gps_synthetic as made_up

    repo = HERE.parent
    archive = subprocess.run(
        ["git", "archive", commit, "workflows", "src"],
        cwd=repo, capture_output=True, check=True,
    ).stdout  # fmt: skip
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        files.extractall(work / "code")
    data, code = work / "data", work / "code"
    outputs = data / "cortex2_outputs" / "digital_clinic"
    clinical = outputs / "feature_reliability" / "gps_clinical"
    daily = outputs / "clinical" / "daily_ema"
    inventory = data / "raphe_outputs" / "digital_clinic" / "inventory"
    for folder in (clinical, daily, inventory / "source_files", data / "active"):
        folder.mkdir(parents=True)
    listed = made_up.write_exports(work / "exports")
    listed.to_parquet(inventory / "source_files" / "gps.parquet", index=False)
    made_up.participant_map().to_csv(
        inventory / "raphe_participant_map.csv", index=False
    )
    made_up.survey().to_csv(data / "active" / "survey_tabular_long.csv", index=False)
    made_up.ema().to_csv(daily / "daily_ema_gps_participants.csv", index=False)

    references = work / "references"
    env = {
        **os.environ,
        "PYTHONPATH": str(code / "src"),
        "CORTEX2_PLACE_REFERENCE_DIR": str(references),
    }
    hashes, notes = {}, {}
    for name in SCRIPTS:
        script = code / "workflows" / name
        text = script.read_text()
        hashes[name] = hashlib.sha256(text.encode()).hexdigest()
        text = text.replace(ROOT_TEXT, str(data))
        if name == "cache_gps_daily_ema_raw.py" and int(pd.__version__[0]) >= 3:
            unit = '    days["date"],\n    utc=True,\n)'
            if text.count(unit) != 1:
                raise RuntimeError("The date conversion is not where it was.")
            text = text.replace(unit, unit + '.astype("datetime64[ns, UTC]")')
        script.write_text(text)

    def run(name: str, *argv: str) -> subprocess.CompletedProcess:
        script = str(code / "workflows" / name)
        note = work / "notes.json"
        note.unlink(missing_ok=True)
        program = _RUNNER.format(
            here=str(HERE),
            code=str(code),
            argv=[script, *argv],
            script=script,
            notes=str(note),
        )
        done = subprocess.run(
            [sys.executable, "-c", program],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if note.exists():
            notes[" ".join([name, *argv])] = json.loads(note.read_text())
        return done

    def must(name: str, *argv: str) -> None:
        done = run(name, *argv)
        if done.returncode:
            raise RuntimeError(f"{name} {argv}: {done.stderr[-2000:]}")

    refusals = {}
    must("build_gps_clinical_weekly_windows.py")
    must("cache_gps_clinical_weekly_raw.py")
    must("cache_gps_daily_ema_raw.py")
    # The two builders stop without a reference.
    failed = run("build_gps_clinical_weekly_features.py")
    refusals["weekly without a reference"] = failed.stderr.strip().split("\n")[-1][:40]
    for person in ("syn-a", "syn-b", "syn-c", "syn-e"):
        must("build_gps_shared_place_reference.py", "--participant", person)
    failed = run("build_gps_shared_place_reference.py", "--participant", "syn-d")
    refusals["reference without a fix"] = failed.stderr.strip().split("\n")[-1]
    empty = (
        "import pandas as pd, numpy as np\n"
        "from cortex2_engine.features.gps_shared_place_reference import save_reference\n"
        "from cortex2_engine.features.gps_home_shared import calculate_home_time\n"
        "from cortex2_engine.features.gps_place_candidates import build_place_candidates\n"
        f"d = sorted({sorted(_dates(made_up, 'syn-d'))!r})\n"
        "c = ['episode_start_ms', 'episode_end_ms', 'duration_ms', 'anchor_latitude',"
        " 'anchor_longitude', 'anchor_accuracy_m', 'representative_latitude',"
        " 'representative_longitude', 'max_anchor_distance_m', 'date']\n"
        "a, p = build_place_candidates(pd.DataFrame(columns=c))\n"
        "h = calculate_home_time(a, supported_duration_ms=0.0, start_ms=0, end_ms=1)\n"
        "save_reference('syn-d', a, p, h, d, source_names=[])\n"
    )
    subprocess.run([sys.executable, "-c", empty], env=env, check=True)
    must("build_gps_clinical_weekly_features.py")
    must("build_daily_ema_gps_features.py")
    failed = run("run_gps_clinical_weekly_features_checkpointed.py")
    refusals["checkpoint runner"] = failed.stderr.strip().split("\n")[-1].split(": ")[0]

    raw_weekly = _read(clinical / "gps_clinical_weekly_raw_points.parquet")
    raw_daily = _read(daily / "daily_ema_gps_raw_points.parquet")
    tables = {
        "weekly_requested_days": clinical
        / "gps_clinical_weekly_requested_days.parquet",
        "weekly_assessments": clinical / "gps_clinical_weekly_assessments.csv",
        "weekly_raw_summary": clinical / "gps_clinical_weekly_raw_points_summary.csv",
        "daily_raw_coverage": daily / "daily_ema_gps_raw_coverage.csv",
        "window_days": clinical
        / "gps_clinical_weekly_daily_features_with_trips.parquet",
        "weekly": clinical / "gps_clinical_weekly_features_with_trips.parquet",
        "weekly_summary": clinical
        / "gps_clinical_weekly_feature_summary_with_trips.csv",
        "daily": daily / "daily_ema_gps_features.parquet",
    }
    kept = {}
    for name in sorted(p.name for p in references.iterdir()):
        folder = references / name
        kept[name] = {
            "metadata": json.loads((folder / "metadata.json").read_text()),
            "assignments": digest_of(pd.read_parquet(folder / "assignments.parquet")),
            "places": digest_of(pd.read_parquet(folder / "places.parquet")),
        }
    return {
        "provenance": {
            "commit": commit,
            "sha256": hashes,
            "input": "tests/gps_synthetic.py",
            "platform": [platform.system(), platform.machine()],
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "refusals": refusals,
        },
        "raw_points": {
            "weekly": {"dtypes": _types(raw_weekly), "digest": digest_of(raw_weekly)},
            "daily": {"dtypes": _types(raw_daily), "digest": digest_of(raw_daily)},
        },
        "references": kept,
        "calls": {k: v for k, v in notes.items() if v},
        "tables": {name: table_of(_read(path)) for name, path in tables.items()},
    }


def _types(table: pd.DataFrame) -> dict[str, str]:
    return {c: str(t) for c, t in table.dtypes.items()}


def _dates(made_up, person: str) -> set[str]:
    days = set(made_up.EMA_DATES[person])
    for date in made_up.ASSESSMENTS[person]:
        end = pd.Timestamp(date)
        days |= {f"{d:%Y-%m-%d}" for d in pd.date_range(end - pd.Timedelta("6D"), end)}
    return days


CONFLICTS_OUT = HERE / "reference" / "gps_conflicts_reference.json"
CACHE_COLUMNS = ["participant_id", "date", "timestamp", "latitude", "longitude"]
CACHE_COLUMNS += ["accuracy"]


def environment() -> str:
    return f"pandas {pd.__version__}, numpy {np.__version__}, {platform.machine()}"


def make_conflicts(work: Path) -> dict:
    """What the old route gives for each case of conflicting fixes."""
    sys.path.insert(0, str(HERE))
    import gps_synthetic as made_up

    out = {}
    for case in made_up.CONFLICTS:
        folder = work / case
        folder.mkdir()
        with made_up.conflicts(case):
            old = make(folder)
        cache = next(folder.rglob("daily_ema_gps_raw_points.parquet"))
        out[case] = {
            "daily": old["tables"]["daily"],
            "weekly": {
                name: digest_of(_read(next(folder.rglob(file))))
                for name, file in (
                    (
                        "window_days",
                        "gps_clinical_weekly_daily_features_with_trips.parquet",
                    ),
                    ("weekly", "gps_clinical_weekly_features_with_trips.parquet"),
                )
            },
            # In the order in which the old daily builder got them.
            "cache": digest_of(pd.read_parquet(cache)[CACHE_COLUMNS]),
            "calls": old["calls"]["build_daily_ema_gps_features.py"],
            "references": {
                person.name: {
                    "metadata": json.loads((person / "metadata.json").read_text()),
                    **{
                        name: table_of(pd.read_parquet(person / f"{name}.parquet"))
                        for name in ("assignments", "places")
                    },
                }
                for person in sorted((folder / "references").iterdir())
            },
        }
    return out


if __name__ == "__main__":
    given = [a for a in sys.argv[1:] if a != "--conflicts"]
    conflicting = len(given) < len(sys.argv) - 1
    out = Path(given[0]) if given else CONFLICTS_OUT if conflicting else OUT
    with tempfile.TemporaryDirectory() as folder:
        if conflicting:
            frozen = json.loads(out.read_text()) if out.exists() else {}
            frozen[environment()] = make_conflicts(Path(folder))
        else:
            frozen = make(Path(folder))
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(frozen, separators=(",", ":")) + "\n")
    print(out.name, out.stat().st_size)
