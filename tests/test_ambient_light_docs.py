"""Registry, pages and example agree with the code; nothing is estimated."""

import importlib.util
import re
import subprocess
import sys

import yaml
from ambient_light_synthetic import REPO

from cortex2_engine.quality.ambient_light_tables import PUBLISHED, TABLES

KEYS = {
    *("study_id", "participant_id", "episode_id", "device_id"),
    *("resolution", "window_id", "start_ms", "end_ms"),
}
# Words of measures that wait for scientific evaluation, and of made-up values.
NOT_HERE = re.compile(
    r"melanop|photop|\bedi\b|\bcct\b|kelvin|circadian|interdaily|intradaily"
    r"|\bl5\b|\bm10\b|mean_lux|median_lux|log_lux|time_above|dose|phq|gad\b"
    r"|interpolat|imput|ffill|bfill|fillna_lux|resampl|recorded_ms|zero_ms"
    r"|color_valid_ms|usable_pieces|max_credit",
    re.IGNORECASE,
)


def registry():
    path = REPO / "feature_registry" / "ambient_light_quality.yaml"
    return yaml.safe_load(path.read_text())["features"]


def test_every_published_field_is_registered_once_or_shared():
    seen = {name: set() for name in PUBLISHED}
    for name, entry in registry().items():
        assert name.startswith("ambient_light_")
        assert {"display_name", "definition", "settings", "limitations"} <= set(entry)
        for table, fields in entry["tables"].items():
            own = set(TABLES[table]) - KEYS
            fields = own if fields == "*" else set(fields)
            assert fields <= own, (name, table, fields - own)
            seen[table] |= fields
    for table, fields in seen.items():
        assert fields == set(TABLES[table]) - KEYS, table
    others = yaml.safe_load((REPO / "feature_registry" / "features.yaml").read_text())
    assert not set(registry()) & set(others["features"])


def test_the_registry_names_real_settings():
    from cortex2_engine.quality.ambient_light_config import AmbientLightConfig

    models = AmbientLightConfig.model_json_schema()["$defs"]
    names = {field for model in models.values() for field in model["properties"]}
    for entry in registry().values():
        assert {s.split(".")[1] for s in entry["settings"]} <= names


def test_pages_made_from_the_code_are_current():
    path = REPO / "workflows" / "render_ambient_light_docs.py"
    spec = importlib.util.spec_from_file_location("render_docs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, make in module.PAGES.items():
        page = REPO / "docs" / "ambient_light" / name
        assert page.read_text() == make(), f"run {path.name}"


def test_light_code_makes_no_value_and_no_waiting_measure():
    source = REPO / "src" / "cortex2_engine"
    files = [p for p in source.rglob("*.py") if "ambient_light" in p.name]
    assert len(files) == 11
    for path in files:
        if path.name == "ambient_light_config.py":
            continue  # It names the retired settings, to refuse them.
        names = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", path.read_text())
        assert not {n for n in names if NOT_HERE.search(n)}, path.name


def test_light_and_the_shared_code_do_not_reach_for_gps():
    source = REPO / "src" / "cortex2_engine"
    files = [p for p in source.rglob("*.py") if "ambient_light" in p.name]
    files += [source / "io" / "study_inputs.py", source / "adapters/mindlamp_screen.py"]
    for path in files:
        assert not re.search(r"^\s*(from|import) .*gps", path.read_text(), re.MULTILINE)


def test_the_example_runs(tmp_path):
    done = subprocess.run(
        [
            sys.executable,
            "-B",
            str(REPO / "examples" / "ambient_light" / "run_demo.py"),
            "--folder",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": str(REPO / "src"), "PATH": ""},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert re.search(r"all +4 +0\.25 +0\.5", done.stdout)
    assert re.search(r"silent +0 +NaN +NaN", done.stdout)
    rule = done.stdout.split("An illustrative hour rule")[1].split("Weeks")[0]
    assert "source files opened: 0" in rule
