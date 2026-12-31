"""The multimodal pages and example agree with the code."""

from __future__ import annotations

import os
import re
import subprocess
import sys

import yaml
from multimodal_synthetic import REPO
from test_gps_docs import ENGINE, _engine_imports

from cortex2_engine.accelerometer.study import episode as acc
from cortex2_engine.multimodal import evidence
from cortex2_engine.multimodal.config import MultimodalStudy
from cortex2_engine.multimodal.sensors import SensorRuns  # noqa: F401 - loads the rest
from cortex2_engine.multimodal.tables import OF_UNIT, PUBLISHED, TABLES, dictionary
from cortex2_engine.quality import ambient_light_pipeline, gps_pipeline

DOCS = REPO / "docs" / "multimodal"


def test_the_field_dictionary_is_current():
    assert (DOCS / "field_dictionary.md").read_text() == dictionary()
    assert set(OF_UNIT) < set(PUBLISHED) < set(TABLES)
    for table in PUBLISHED:
        assert all(all(text) for text in TABLES[table].values()), table


def test_links_options_and_the_study_file_of_the_page():
    text = (DOCS / "README.md").read_text()
    for link in re.findall(r"\]\(([^)#]+)\)", text):
        assert (DOCS / link).exists(), link
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "COLUMNS": "200"}
    shown = subprocess.run(
        [sys.executable, "-B", "-m", "cortex2_engine.cli", "multimodal", "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    for option in set(re.findall(r"^\| `(--[a-z-]+)", text, re.MULTILINE)):
        assert option in shown, option
    raw = yaml.safe_load(re.search(r"```yaml\n(.*?)```", text, re.DOTALL)[1])
    study = MultimodalStudy.model_validate(raw)
    assert study.windows.clock and set(study.sensors) == set(study.eligibility["main"])
    for table in re.findall(r"`(joint_\w+|co_\w+|sensor_\w+|cohort_\w+)`", text):
        assert table in PUBLISHED or table == "sensor_windows", table


def test_the_code_behind_saved_evidence_is_part_of_its_key(monkeypatch):
    """A changed reader, rule or arithmetic must make saved evidence invalid."""
    covered = set()

    def note(paths):
        covered.update(p.resolve() for p in paths)
        return "0"

    modules = (evidence, acc, ambient_light_pipeline, gps_pipeline)
    caches = [evidence.evidence_code, *(m.stage_code for m in modules[1:])]
    for module in modules:
        monkeypatch.setattr(module, "stage_code_digest", note)
    for made in caches:
        made.cache_clear()
    try:
        evidence.evidence_code()
    finally:
        for made in caches:
            made.cache_clear()
    used = _engine_imports(ENGINE / "multimodal" / "evidence.py")
    # Settings and declared bounds are in the key as values.
    values = {
        "config.py",
        "products.py",
        "source_availability.py",
        "local_time.py",
    }
    assert {p.name for p in used} - {p.name for p in covered} <= values
    names = {p.name for p in covered}
    assert {"sampling.py", "gps_pipeline_qc.py", "ambient_light_ingest.py"} <= names


def test_the_package_fills_nothing_in_and_nobody_depends_on_it():
    own = sorted((ENGINE / "multimodal").glob("*.py"))
    own.append(ENGINE / "windows" / "interval_sets.py")
    for path in own:
        text = path.read_text()
        assert not re.search(r"\.(interpolate|ffill|bfill|resample|interp)\(", text)
    others = [p for p in ENGINE.rglob("*.py") if p not in own and p.name != "cli.py"]
    # The validation runs take published multimodal studies as their references.
    others = [p for p in others if p.parent.name != "validation"]
    assert not [p.name for p in others if "multimodal" in p.read_text()]
    # The arithmetic of intervals knows no sensor.
    text = (ENGINE / "windows" / "interval_sets.py").read_text().lower()
    assert not re.search(r"\b(accelerometer|gps|light|screen)\b", text)


def test_the_example_runs(tmp_path):
    done = subprocess.run(
        [
            sys.executable,
            "-B",
            str(REPO / "examples" / "multimodal" / "run_demo.py"),
            "--folder",
            str(tmp_path),
        ],
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    out = done.stdout
    assert "published: True" in out
    assert "09:00  all three in 1 of 1 bins of 60 minutes" in out
    assert "09:00  all three in 0 of 3 bins of 20 minutes" in out
    assert "09:00  GPS and motion supported at once: 0 s" in out
    assert "10:00  GPS and motion supported at once: 5 s" in out
    assert "again, files opened: 0" in out
