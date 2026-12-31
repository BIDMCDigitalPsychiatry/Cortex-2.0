"""The GPS pages, profiles and example agree with the code."""

import ast
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

from cortex2_engine.quality.gps_cli import daily_main, weekly_main
from cortex2_engine.quality.gps_config import load_gps_profile
from cortex2_engine.quality.gps_pipeline import stage_code
from cortex2_engine.quality.gps_tables import PUBLISHED, TABLES

REPO = Path(__file__).resolve().parents[1]
ENGINE = REPO / "src" / "cortex2_engine"
DOCS = REPO / "docs" / "gps"


def test_pages_made_from_the_code_are_current():
    path = REPO / "workflows" / "render_gps_docs.py"
    spec = importlib.util.spec_from_file_location("render_gps_docs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, make in module.PAGES.items():
        assert (DOCS / name).read_text() == make(), f"run {path.name}"
    for table in PUBLISHED:
        assert all(all(text) for text in TABLES[table].values()), table


def test_links_and_options_of_the_pages_exist(capsys):
    for page in [*DOCS.glob("*.md"), REPO / "docs" / "shared_processing.md"]:
        for link in re.findall(r"\]\(([^)#]+)\)", page.read_text()):
            assert (page.parent / link).exists(), (page.name, link)
    helps = ""
    for command in (weekly_main, daily_main):
        with pytest.raises(SystemExit):
            command(["--help"])
        helps += capsys.readouterr().out
    text = (DOCS / "README.md").read_text() + (DOCS / "migration.md").read_text()
    for option in set(re.findall(r"`(--[a-z-]+)", text)):
        assert option in helps, option


def test_the_profiles_differ_where_the_page_says():
    folder = REPO / "configs" / "gps"
    weekly = load_gps_profile(folder / "clinical_weekly_v1.yaml")
    daily = load_gps_profile(folder / "daily_ema_v1.yaml")
    assert weekly.support == daily.support and weekly.support.max_gap_ms == 60_000
    assert weekly.places.compatibility_multiplier == 1.0
    assert daily.places.compatibility_multiplier == 2.0
    assert weekly.fixes.quality_control and not daily.fixes.quality_control
    assert weekly.trips.allocation_timezone == "America/New_York"
    assert daily.trips is None
    assert weekly.time == daily.time and weekly.time.timezone == "UTC"


def _engine_imports(path: Path) -> set[Path]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            "cortex2_engine"
        ):
            base = ENGINE.joinpath(*node.module.split(".")[1:])
            names = [base / f"{a.name}.py" for a in node.names]
            out |= {p for p in (base.with_suffix(".py"), *names) if p.exists()}
    return out


def test_every_calculation_is_part_of_the_stage_keys(monkeypatch):
    """A changed feature module must make the saved evidence invalid."""
    from cortex2_engine.quality import gps_pipeline

    covered = set()

    def note(paths):
        covered.update(Path(p).resolve() for p in paths)
        return "0"

    monkeypatch.setattr(gps_pipeline, "stage_code_digest", note)
    stage_code.cache_clear()
    stage_code()
    stage_code.cache_clear()
    todo, seen = [ENGINE / "features" / "gps_windows.py"], set()
    while todo:
        path = todo.pop()
        if path not in seen:
            seen.add(path)
            todo += _engine_imports(path)
    assert len(seen) > 8
    assert {p.name for p in seen} <= {p.name for p in covered}


def test_shared_code_and_the_other_sensors_do_not_reach_for_gps():
    shared = [
        *(ENGINE / "io").glob("*.py"),
        *(ENGINE / "windows").glob("*.py"),
        *(ENGINE / "execution").glob("*.py"),
        ENGINE / "quality" / "common_fields.py",
        *(p for p in ENGINE.rglob("*.py") if "ambient_light" in p.name),
        *(ENGINE / "accelerometer").rglob("*.py"),
    ]
    pattern = re.compile(r"^\s*(from|import) .*gps", re.MULTILINE)
    assert not [p.name for p in shared if pattern.search(p.read_text())]


def test_the_production_path_fills_nothing_in():
    """Research imputation and degradation stay outside of it."""
    files = [p for p in (ENGINE / "quality").glob("gps_*.py")]
    files += [ENGINE / "features/gps_windows.py", ENGINE / "adapters/mindlamp_gps.py"]
    for path in files:
        names = {
            getattr(n, "attr", None) or getattr(n, "id", None) or ""
            for n in ast.walk(ast.parse(path.read_text()))
        }
        assert not names & {"interpolate", "ffill", "bfill", "interp", "resample"}
        assert not [
            p for p in _engine_imports(path) if re.search("degrad|imput", p.name)
        ]


def test_the_example_runs(tmp_path):
    done = subprocess.run(
        [
            sys.executable,
            "-B",
            str(REPO / "examples" / "gps" / "run_demo.py"),
            "--folder",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": str(REPO / "src"), "PATH": ""},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    week, daily = done.stdout.split("Daily survey")
    # 0 to 60,000 ms counts and 60,000 to 120,001 ms does not. The daily workflow
    # keeps the fix at 95 degrees north in between, so there both parts count.
    assert re.search(r"2025-06-02 +5 +1 +60000\.0 +supported", week)
    assert re.search(r"2025-06-02 +5 +3 +120001\.0 +supported +1", daily)
    again = done.stdout.split("The week again")[1].split("Another rule")[0]
    assert again.count("GPS files opened: 0") == 2
