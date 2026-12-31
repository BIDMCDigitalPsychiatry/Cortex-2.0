"""The validation pages, template and example agree with the code."""

from __future__ import annotations

import os
import re
import subprocess
import sys

import yaml
from multimodal_synthetic import REPO

import cortex2_engine
from cortex2_engine.validation import load_validation_study
from cortex2_engine.validation.config import Criteria, ValidationStudy
from cortex2_engine.validation.tables import PUBLISHED, TABLES, dictionary

DOCS = REPO / "docs" / "validation"
ENGINE = REPO / "src" / "cortex2_engine"
TEMPLATE = REPO / "configs" / "validation" / "observability_v1.yaml"
ENV = {**os.environ, "PYTHONPATH": str(REPO / "src"), "COLUMNS": "200"}


def python(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-B", *map(str, args)],
        env=ENV, capture_output=True, text=True, check=False,
    )  # fmt: skip


def test_the_field_dictionary_is_current():
    assert (DOCS / "field_dictionary.md").read_text() == dictionary()
    for table in PUBLISHED:
        assert all(all(text) for text in TABLES[table].values()), table


def test_links_options_tables_and_settings_of_the_pages():
    text = (DOCS / "README.md").read_text()
    for page in DOCS.glob("*.md"):
        for link in re.findall(r"\]\(([^)#]+)\)", page.read_text()):
            assert (DOCS / link).exists(), link
    shown = python("-m", "cortex2_engine.cli", "validation", "--help").stdout
    for option in set(re.findall(r"^\| `(--[a-z-]+)", text, re.MULTILINE)):
        assert option in shown, option
    questions = text.split("## The five questions")[1].split("Not reused")[0]
    named = {
        name
        for row in questions.splitlines()[4:]
        for cell in row.split("|")[5:6]
        for name in re.findall(r"`(\w+)`", cell)
    }
    assert named <= set(PUBLISHED)
    assert set(PUBLISHED) - named == {
        "references", "availability", "experiments", "status",
    }  # fmt: skip
    for name in re.findall(r"`(test_\w+\.py)`", questions):
        assert (REPO / "tests" / name).exists(), name
    settings = text.split("## Study file")[1].split("## Run it")[0]
    assert set(ValidationStudy.model_fields) <= set(re.findall(r"`(\w+)`", settings))
    assert set(Criteria.model_fields) <= set(re.findall(r"`(\w+)`", settings))
    for part in ("reliability", "loss", "synchrony", "mechanisms", "timing",
                 "thresholds", "resolution", "statistics", "computation"):  # fmt: skip
        own = ValidationStudy.model_fields[part].annotation.model_fields
        (row,) = (r for r in settings.splitlines() if r.startswith(f"| `{part}` |"))
        assert set(own) == set(re.findall(r"`(\w+)`", row)) - {part}, part


def test_the_template_is_a_study_file_and_proposes_no_error_limit():
    study = load_validation_study(TEMPLATE)
    assert set(yaml.safe_load(TEMPLATE.read_text())) <= set(
        ValidationStudy.model_fields
    )
    assert not study.is_synthetic and study.thresholds.max_error == {}
    assert set(study.studies_of(study.loss)) == {"daily", "weekly"}
    assert {p.rule_status for p in study.thresholds.profiles.values()} == {"candidate"}


def test_nothing_is_filled_in_and_no_sensor_depends_on_it():
    own = sorted((ENGINE / "validation").glob("*.py"))
    for path in own:
        text = path.read_text()
        assert not re.search(
            r"\.(interpolate|ffill|bfill|resample|interp|asfreq)\(", text
        ), path.name
        assert not re.search(r"\b(requests|urllib|socket|httpx)\b", text), path.name
    # Only the command imports it, and only when it is called.
    for path in ENGINE.rglob("*.py"):
        if path not in own and "cortex2_engine.validation" in path.read_text():
            assert path.name == "cli.py"
    done = python("-c", "import sys, cortex2_engine.cli; "
                  "print('cortex2_engine.validation' in sys.modules)")  # fmt: skip
    assert done.stdout.strip() == "False", done.stderr
    done = python("-c", "import cortex2_engine.validation")
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
    assert cortex2_engine is not None


def test_the_example_runs(tmp_path):
    folder = tmp_path / "demo"
    done = python(REPO / "examples" / "validation" / "run_demo.py", "--folder", folder,
                  "--people", 2, "--days", 2, "--workers", 2)  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.count("published True") == 2  # No week fits
    assert "\npublished: True" in done.stdout
    assert "again, files opened: 0" in done.stdout
    assert "drift of a clock (no_outside_clock)" in done.stdout
