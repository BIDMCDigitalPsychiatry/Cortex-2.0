"""Writes the ambient light reference pages that are made from the code.

    docs/ambient_light/field_dictionary.md   registry and table definitions
    docs/ambient_light/configuration.md      settings models and the profile

Run it after changing a field, a registry entry or a setting:

    PYTHONPATH=src python workflows/render_ambient_light_docs.py

A test fails if a page is out of date. It reads no study data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, get_args, get_origin

import yaml
from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from cortex2_engine.quality.ambient_light_config import AmbientLightConfig
from cortex2_engine.quality.ambient_light_tables import PUBLISHED, TABLES

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs" / "ambient_light"
PROFILE = REPO / "configs" / "ambient_light" / "digital_clinic_v2.yaml"
REGISTRY = REPO / "feature_registry" / "ambient_light_quality.yaml"
MADE = "Made by `workflows/render_ambient_light_docs.py`. Do not edit by hand."


def _cell(value) -> str:
    return " ".join(str(value).split()).replace("|", "\\|")


def _codes(values) -> str:
    return ", ".join(f"`{v}`" for v in values) or "–"


def field_dictionary() -> str:
    """Returns the page of registered measures and published fields."""
    features = yaml.safe_load(REGISTRY.read_text())["features"]
    lines = [
        "# Ambient light: measures and fields",
        "",
        MADE,
        "",
        "Every measure describes recording or measurement quality of observed",
        "readings. A count or fraction is one of readings, never of time.",
        "",
        "## Measures",
        "",
        "| Measure | Meaning | Tables | Settings | Limits |",
        "|---|---|---|---|---|",
    ]
    for name, entry in features.items():
        cells = (
            f"{entry['display_name']} (`{name}`)",
            entry["definition"],
            _codes(entry["tables"]),
            _codes(entry["settings"]),
            entry["limitations"],
        )
        lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    lines += [
        "",
        "## Tables",
        "",
        "`quality`, `intervals`, `eligibility` and `context` are one table per kind",
        "of window, as `quality_hour`. The minute table has no fields that need",
        "hours or days.",
    ]
    for table in PUBLISHED:
        lines += ["", f"### `{table}`", ""]
        lines += ["| Field | Type | Unit | Meaning |", "|---|---|---|---|"]
        for field, (dtype, unit, meaning) in TABLES[table].items():
            lines.append(f"| `{field}` | {dtype} | {unit} | {_cell(meaning)} |")
    return "\n".join(lines) + "\n"


def _type(annotation) -> str:
    choices = [a for a in get_args(annotation) if isinstance(a, str)]
    if get_origin(annotation) is Literal:
        choices = get_args(annotation)
    if choices:
        return " or ".join(f"`{c}`" for c in choices)
    text = str(annotation)
    for word, name in (
        ("dict", "mapping"),
        ("list", "list"),
        ("bool", "true or false"),
        ("float", "number"),
        ("int", "whole number"),
        ("str", "text"),
    ):
        if word in text or getattr(annotation, "__name__", "") == word:
            return name
    return text


def _range(field) -> str:
    signs = {"gt": ">", "ge": "≥", "lt": "<", "le": "≤"}
    parts = []
    for limit in field.metadata:
        for name, sign in signs.items():
            value = getattr(limit, name, None)
            if value is not None:
                parts.append(f"{sign} {value:g}")
        if getattr(limit, "min_length", None):
            parts.append(f"at least {limit.min_length} entries")
    return ", ".join(parts) or "–"


def _value(value) -> str:
    text = yaml.safe_dump(value, default_flow_style=True, width=1000)
    return f"`{text.replace('...', '').strip()}`"


def _model(annotation) -> type[BaseModel] | None:
    for kind in (annotation, *get_args(annotation)):
        if isinstance(kind, type) and issubclass(kind, BaseModel):
            return kind
    return None


def configuration() -> str:
    """Returns the settings page."""
    raw = yaml.safe_load(PROFILE.read_text())["ambient_light"]
    clinic = AmbientLightConfig.model_validate(raw).model_dump(mode="json")
    lines = [
        "# Ambient light settings, version 2",
        "",
        MADE,
        "",
        "`settings_version: 2` is required. Settings of version 1 are refused with",
        "the name of what replaces them: see [migration.md](migration.md).",
    ]
    for name, section in AmbientLightConfig.model_fields.items():
        model = _model(section.annotation)
        if model is None:
            continue
        lines += ["", f"## `{name}`", "", _cell(model.__doc__), ""]
        lines += [
            "| Setting | Purpose | Type | Units | Allowed | Default | Digital Clinic | Why | After a change |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for key, field in model.model_fields.items():
            facts = field.json_schema_extra
            default = field.get_default(call_default_factory=True)
            cells = (
                f"`{key}`",
                field.description,
                _type(field.annotation),
                facts["units"],
                _range(field),
                "must be stated" if default is PydanticUndefined else _value(default),
                _value(clinic[name][key]),
                facts["why"],
                facts["redo"],
            )
            lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    return "\n".join(lines) + "\n"


PAGES = {
    "field_dictionary.md": field_dictionary,
    "configuration.md": configuration,
}


def main() -> None:
    for name, make in PAGES.items():
        (DOCS / name).write_text(make())
        print(f"Wrote docs/ambient_light/{name}")


if __name__ == "__main__":
    main()
