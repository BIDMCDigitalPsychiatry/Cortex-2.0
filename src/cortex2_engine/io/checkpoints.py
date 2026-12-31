"""Saved stages that are checked for content and ownership before reuse.

:class:`CheckedProductStore` keeps the layout, the keys and the folder swap of
``io.products.ProductStore``. It adds what a workflow with several people and
devices needs: every table carries a footer that names its stage, key and run,
and a table is reused only when its bytes, footer and rows all are what was
asked for. How a table is written and read, and which schema version is
current, come from the sensor's subclass.

:class:`StageKeys` builds the dependency records those keys are made from.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from cortex2_engine.canonical.storage import sha256_file
from cortex2_engine.io.products import RECORD_NAME, ProductStore, code_digest, digest


def stage_code_digest(paths: Iterable[str | Path]) -> str:
    """Content hash of the source files behind one stage.

    Raises:
        ValueError: Two files have the same name. ``code_digest`` tells files
            apart by name, so one of the two would not count.
    """
    paths = [Path(p) for p in paths]
    if len({p.name for p in paths}) != len(paths):
        raise ValueError("Two source files of one stage have the same name.")
    return code_digest(paths)


class StageKeys:
    """Dependency records of the stages of one unit.

    Args:
        common: What every stage of the unit depends on, such as the identity
            of the unit and the versions of code and schema.
        code: Stage group -> content hash of its code.
    """

    def __init__(self, common: Mapping[str, Any], code: Mapping[str, str]):
        self.common = dict(common)
        self.code = code

    def record(self, stage: str, group: str, **inputs) -> dict[str, Any]:
        """The record of one stage: common part, name, code and its own inputs."""
        repeated = set(inputs) & {*self.common, "stage", "code"}
        if repeated:
            raise ValueError(f"A stage input repeats {sorted(repeated)}.")
        return {**self.common, "stage": stage, "code": self.code[group], **inputs}


def words_of(column: pd.Series) -> set[str]:
    """The distinct words of a column, without building a text column."""
    if isinstance(column.dtype, pd.CategoricalDtype):
        codes = pd.unique(column.cat.codes)
        return {str(column.cat.categories[c]) for c in codes if c >= 0}
    return {str(word) for word in column.dropna().unique()}


def carries_only(table: pd.DataFrame, column: str, words: set[str]) -> bool:
    """Whether every row has one of these words in ``column``.

    A missing column or a null in any row is a no. Nulls are found before
    anything is written as text, so none can pass as the word "nan" or "None".
    A table without rows needs the column only.
    """
    if column not in table or table[column].isna().any():
        return False
    return words_of(table[column]) <= words


def belongs_to(
    table: pd.DataFrame, identity: Mapping[str, str], devices: set[str] | None = None
) -> bool:
    """Whether every row carries this identity and one of these devices.

    Every column of ``identity`` is required, and ``device_id`` when devices are
    given. Ask only for what the table's schema has.
    """
    asked = {column: {str(word)} for column, word in identity.items()}
    if devices is not None:
        asked["device_id"] = devices
    return all(carries_only(table, column, words) for column, words in asked.items())


class CheckedProductStore(ProductStore):
    """A product store whose tables carry a footer and an owner.

    Layout, as the shared store:
        root/<stage>/<unit token>/<table>.parquet
        root/<stage>/<unit token>/record.json

    A unit is one identity: study, participant, source and episode. The tables
    must carry the identity they are asked for, or they are not reused.

    A subclass says how its tables are kept: :meth:`write_table`,
    :meth:`read_table`, :meth:`schema_version`, :meth:`code_version` and
    ``bytes_per_row``.
    """

    #: Memory of one row while its table is read or written.
    bytes_per_row: int

    def write_table(
        self, table: pd.DataFrame, path: Path, name: str, footer: Mapping[str, Any]
    ) -> None:
        """Checks a table and writes it with its footer."""
        raise NotImplementedError

    def read_table(self, path: Path) -> tuple[pd.DataFrame, dict]:
        """Reads a table and its footer. ValueError: it is of another version."""
        raise NotImplementedError

    def schema_version(self, name: str) -> str:
        raise NotImplementedError

    def code_version(self) -> str:
        """Version of the workflow, written into every footer."""
        raise NotImplementedError

    def owner_columns(self, name: str) -> tuple[str, ...]:
        """Ownership columns that the table's schema has and allows no null in.

        They are checked even where the caller cannot say which words to
        expect, as for the devices of the first table that names them.
        """
        return ()

    def _is_owned(self, table, name: str, identity, devices) -> bool:
        return belongs_to(table, identity or {}, devices) and not any(
            column not in table or table[column].isna().any()
            for column in self.owner_columns(name)
        )

    def record(self, stage: str, unit_id: str) -> dict | None:
        """The saved record of a stage, whatever its key, or None."""
        try:
            return json.loads((self.folder(stage, unit_id) / RECORD_NAME).read_text())
        except (OSError, ValueError):
            return None

    def load(
        self,
        stage: str,
        unit_id: str,
        dependencies: dict,
        *,
        identity: Mapping[str, str] | None = None,
        devices: set[str] | None = None,
        memory=None,
    ) -> dict[str, pd.DataFrame] | None:
        """Returns the saved tables, or None if they cannot be reused.

        Reuse needs the same key, intact files, footers that name this stage,
        this key and the recorded run, and rows of the asked identity and
        devices only: a missing column or a null owner in any row is refused.

        Args:
            stage, unit_id, dependencies: What to load.
            identity: ``study_id``, ``participant_id`` and ``episode_id``.
            devices: Devices the rows may belong to.
            memory: Guard checked before a table is read.
        """
        record = self.record(stage, unit_id)
        key = digest(dependencies)
        if record is None or record.get("key") != key:
            return None
        folder = self.folder(stage, unit_id)
        tables = {}
        for name, saved in record["tables"].items():
            path = folder / f"{name}.parquet"
            if not path.exists() or sha256_file(path) != saved["sha256"]:
                return None
            if memory is not None:
                memory.require(
                    int(saved["rows"]) * self.bytes_per_row, "reading a saved table"
                )
            try:
                table, footer = self.read_table(path)
            except ValueError:
                return None
            if (
                footer.get("stage_key") != key
                or footer.get("stage") != stage
                or footer.get("run_id") != record.get("run_id")
                or footer.get("schema_version") != self.schema_version(name)
                or not self._is_owned(table, name, identity, devices)
            ):
                return None
            tables[name] = table
        return tables

    def save(
        self,
        stage: str,
        unit_id: str,
        dependencies: dict,
        tables: dict[str, pd.DataFrame],
        *,
        run_id: str | None = None,
        identity: Mapping[str, str] | None = None,
        memory=None,
    ) -> str:
        """Saves the tables of one stage atomically and returns their key."""
        for name, table in tables.items():
            if not self._is_owned(table, name, identity, None):
                raise RuntimeError(f"{name} holds rows of another identity.")
        folder = self.folder(stage, unit_id)
        building = folder.with_name(f".{folder.name}.{os.getpid()}.tmp")
        shutil.rmtree(building, ignore_errors=True)
        building.mkdir(parents=True)
        key = digest(dependencies)
        record = {
            "key": key,
            "run_id": run_id,
            "dependencies": dependencies,
            "tables": {},
        }
        footer = {
            "run_id": run_id,
            "stage": stage,
            "stage_key": key,
            "study_code_version": self.code_version(),
        }
        try:
            for name, table in tables.items():
                path = building / f"{name}.parquet"
                if memory is not None:
                    memory.require(len(table) * self.bytes_per_row, "saving a table")
                self.write_table(table, path, name, footer)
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
        finally:
            shutil.rmtree(building, ignore_errors=True)
        return key
