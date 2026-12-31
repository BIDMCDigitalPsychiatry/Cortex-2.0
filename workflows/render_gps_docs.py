"""Writes the GPS reference pages that are made from the code.

    docs/gps/field_dictionary.md   table definitions
    docs/gps/configuration.md      settings models and both profiles

Run it after changing a field or a setting:

    PYTHONPATH=src python workflows/render_gps_docs.py

A test fails if a page is out of date. It reads no study data.
"""

from __future__ import annotations

import inspect
from pathlib import Path

from pydantic import BaseModel

from cortex2_engine.quality.gps_config import GPSConfig, load_gps_profile
from cortex2_engine.quality.gps_tables import OLDER, PUBLISHED, TABLES

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs" / "gps"
PROFILES = ("clinical_weekly_v1", "daily_ema_v1")
#: Tables that not every workflow has.
WORKFLOWS_OF = {
    "window_days": ("clinical_weekly",),
    "windows": ("clinical_weekly",),
    "trip_allocation": ("clinical_weekly",),
    "ema_days": ("daily_ema",),
}
MADE = "Made by `workflows/render_gps_docs.py`. Do not edit by hand."


def _cell(value) -> str:
    return " ".join(str(value).split()).replace("|", "\\|")


def field_dictionary() -> str:
    """Returns the page of published fields."""
    lines = [
        "# GPS: tables and fields",
        "",
        MADE,
        "",
        "A null is never a zero. No table holds a coordinate. The older files under",
        "`older/` have a part of these fields, with their former names, order and",
        "types: see [migration.md](migration.md).",
    ]
    lines += ["", "## Which workflow has which table", ""]
    lines += ["| Table | `clinical_weekly` | `daily_ema` |", "|---|---|---|"]
    for table in PUBLISHED:
        marks = ("yes" if w in WORKFLOWS_OF.get(table, OLDER) else "–" for w in OLDER)
        lines.append(f"| `{table}` | " + " | ".join(marks) + " |")
    for table in PUBLISHED:
        lines += ["", f"## `{table}`", ""]
        lines += ["| Field | Type | Unit | Meaning |", "|---|---|---|---|"]
        for field, (dtype, unit, meaning) in TABLES[table].items():
            lines.append(f"| `{field}` | {dtype} | {unit} | {_cell(meaning)} |")
    return "\n".join(lines) + "\n"


def configuration() -> str:
    """Returns the settings page."""
    profiles = [
        load_gps_profile(REPO / "configs" / "gps" / f"{name}.yaml").model_dump()
        for name in PROFILES
    ]
    lines = [
        "# GPS settings",
        "",
        MADE,
        "",
        "A setting that changes a value has no default: each profile states it.",
        "`computation` changes no value.",
    ]
    for name, field in GPSConfig.model_fields.items():
        kinds = [field.annotation, *getattr(field.annotation, "__args__", ())]
        models = [k for k in kinds if isinstance(k, type) and issubclass(k, BaseModel)]
        if not models:
            continue
        text = inspect.getdoc(models[0])
        lines += ["", f"## `{name}`", "", text.split("\nAttributes:")[0].strip(), ""]
        if "\nAttributes:" in text:
            notes = inspect.cleandoc(text.split("\nAttributes:\n")[1])
            lines += ["```text", notes, "```", ""]
        lines += [f"| Setting | `{'` | `'.join(PROFILES)}` |", "|---|---|---|"]
        for key in models[0].model_fields:
            values = ("–" if p[name] is None else f"`{p[name][key]}`" for p in profiles)
            lines.append(f"| `{key}` | " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


PAGES = {"field_dictionary.md": field_dictionary, "configuration.md": configuration}


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    for name, make in PAGES.items():
        (DOCS / name).write_text(make())
        print(f"wrote docs/gps/{name}")


if __name__ == "__main__":
    main()
