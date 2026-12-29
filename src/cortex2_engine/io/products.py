"""Saved results of processing stages, reused only when nothing relevant changed.

Each stage saves its tables for one unit, usually an episode, together with a
record of everything the result depends on: input files, code, schema,
settings and the results of earlier stages. The record is hashed into a key.
A saved result is used again only if its key is the same and its files are
intact.

This generalizes the per-person checkpoints in
workflows/run_gps_clinical_weekly_features_checkpointed.py.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from cortex2_engine.canonical.storage import sha256_file

RECORD_NAME = "record.json"


def digest(value) -> str:
    """Hashes any value that can be written as JSON."""
    text = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def code_digest(paths: Iterable[str | Path]) -> str:
    """Hashes the content of source files."""
    return digest({Path(p).name: sha256_file(Path(p)) for p in sorted(map(str, paths))})


def unit_token(unit_id: str) -> str:
    """Returns a folder name for a unit that does not show its identifier."""
    return hashlib.sha256(str(unit_id).encode("utf-8")).hexdigest()[:16]


def write_atomic(path: Path, write) -> None:
    """Writes under a temporary name and then renames."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class ProductStore:
    """
    Results of named stages, one folder per stage and unit.

    Layout:
        root/<stage>/<unit token>/<table>.parquet
        root/<stage>/<unit token>/record.json

    A folder is filled under a temporary name and moved into place when it is
    complete, so an interrupted run never leaves a result that looks whole.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()

    def folder(self, stage: str, unit_id: str) -> Path:
        return self.root / stage / unit_token(unit_id)

    def load(
        self, stage: str, unit_id: str, dependencies: dict
    ) -> dict[str, pd.DataFrame] | None:
        """Returns the saved tables, or None if they cannot be reused."""
        folder = self.folder(stage, unit_id)
        try:
            record = json.loads((folder / RECORD_NAME).read_text())
        except (OSError, ValueError):
            return None
        if record.get("key") != digest(dependencies):
            return None
        tables = {}
        for name, saved in record["tables"].items():
            path = folder / f"{name}.parquet"
            if not path.exists() or sha256_file(path) != saved["sha256"]:
                return None
            tables[name] = pd.read_parquet(path)
        return tables

    def save(
        self,
        stage: str,
        unit_id: str,
        dependencies: dict,
        tables: dict[str, pd.DataFrame],
    ) -> str:
        """Saves the tables of one stage and returns their key."""
        folder = self.folder(stage, unit_id)
        building = folder.with_name(f".{folder.name}.{os.getpid()}.tmp")
        shutil.rmtree(building, ignore_errors=True)
        building.mkdir(parents=True)
        key = digest(dependencies)
        record = {"key": key, "dependencies": dependencies, "tables": {}}
        for name, table in tables.items():
            path = building / f"{name}.parquet"
            table.to_parquet(path, index=False, compression="zstd")
            record["tables"][name] = {
                "rows": len(table),
                "sha256": sha256_file(path),
            }
        # The record is written last: without it, nothing is reused.
        (building / RECORD_NAME).write_text(
            json.dumps(record, indent=2, default=str) + "\n"
        )
        shutil.rmtree(folder, ignore_errors=True)
        os.replace(building, folder)
        return key
