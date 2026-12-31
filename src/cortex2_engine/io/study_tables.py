"""Reads small study tables without changing what they say.

Study windows, source intervals, analysis windows and episode links are tables
that people and programs write by hand or by script. They come as CSV, as
Parquet or as a DataFrame, and all three must mean the same.

* The extension names the format. No other parser is tried.
* A CSV cell is read as text. An empty cell is missing. ``001``, ``1``, ``NA``
  and long numbers in an identity column are ids, exactly as written.
* An id of another type is taken only when it has one text: text or a whole
  number. A floating point id is refused, since ``1.0`` may have been ``1``,
  ``001`` or a longer number.

Messages name the table, the column and row numbers (the first data row is
row 1). They never show a value or a path, so they can be logged.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

#: Part of saved results that rest on these tables. Increment when a helper of
#: study inputs gives another result for the same table.
STUDY_INPUT_VERSION = "1.2"
#: Words for a missing value outside identity columns, in lower case.
NULL_WORDS = frozenset(
    {"", "na", "n/a", "#n/a", "nan", "-nan", "nat", "null", "none", "<na>"}
)


class StudyInputError(ValueError):
    """A study table that cannot be used. The text holds no value and no path."""


class StudyInputWarning(UserWarning):
    """Something about a study table that a person should check."""


def rows_text(wrong: Iterable) -> str:
    """Names the first rows where ``wrong`` holds."""
    found = np.flatnonzero(np.asarray(list(wrong), dtype=bool)) + 1
    more = f" and {len(found) - 5} more" if len(found) > 5 else ""
    label = "row" if len(found) == 1 else "rows"
    return f"{label} {', '.join(map(str, found[:5]))}{more}"


def is_missing(value) -> bool:
    """Whether a cell holds no value. An empty or blank text is missing."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (float, np.floating)):
        return bool(np.isnan(value))
    return isinstance(value, np.datetime64) and bool(np.isnat(value))


def _read_csv(path: Path, what: str) -> pd.DataFrame:
    try:
        with path.open(newline="", encoding="utf-8-sig") as file:
            lines = [line for line in csv.reader(file, strict=True) if line]
    except (ValueError, csv.Error):  # Includes text that cannot be decoded.
        raise StudyInputError(
            f"The {what} file is named .csv but is not valid CSV text in UTF-8. "
            "Export it again, or give it the extension of its real format."
        ) from None
    if not lines:
        raise StudyInputError(f"The {what} file is empty: it has no header line.")
    header, *rows = lines
    wrong = [len(row) != len(header) for row in rows]
    if any(wrong):
        raise StudyInputError(
            f"The {what} file has more or fewer cells than its header in "
            f"{rows_text(wrong)}. Correct the file; no cell is guessed."
        )
    return pd.DataFrame(rows, columns=header, dtype=object)


def _read_parquet(path: Path, what: str) -> pd.DataFrame:
    try:
        # Whole numbers beside nulls stay whole numbers.
        with pq.ParquetFile(path) as file:
            return file.read().to_pandas(integer_object_nulls=True)
    except (pa.ArrowException, ValueError):
        raise StudyInputError(
            f"The {what} file is named .parquet but cannot be read as Parquet. "
            "Export it again, or give it the extension of its real format."
        ) from None


_READERS = {".csv": _read_csv, ".parquet": _read_parquet}


def read_input_table(source: str | Path | pd.DataFrame, what: str) -> pd.DataFrame:
    """Reads one study table.

    Args:
        source: A ``.csv`` or ``.parquet`` file, or a DataFrame, which is copied.
        what: What messages call the table, such as "source interval".

    Returns:
        A table of plain objects with rows numbered from 0. Missing cells are
        None. Text is as written; an unnamed index column is left out.

    Raises:
        StudyInputError: Another extension, a missing, unreadable or malformed
            file, or a repeated column name.
    """
    if isinstance(source, pd.DataFrame):
        table = source
        named = [n for n in table.index.names if n is not None]
        if named and not set(named) & set(table.columns):
            table = table.reset_index()
    else:
        path = Path(source)
        reader = _READERS.get(path.suffix.lower())
        if reader is None:
            raise StudyInputError(
                f"The {what} file has the extension {path.suffix or '(none)'!r}. "
                "Supported are .csv and .parquet. Convert the file."
            )
        if not path.is_file():
            raise StudyInputError(f"The {what} file does not exist. Check its path.")
        try:
            table = reader(path, what)
        except OSError as error:
            raise StudyInputError(
                f"The {what} file cannot be opened ({type(error).__name__}). "
                "Check its permissions."
            ) from None
    names = [str(c) for c in table.columns]
    keep = [name != "" for name in names]
    if len({n for n in names if n}) != sum(keep):
        raise StudyInputError(f"The {what} table repeats a column name.")
    out = {
        name: [None if is_missing(v) else v for v in table.iloc[:, i].astype(object)]
        for i, name in enumerate(names)
        if keep[i]
    }
    return pd.DataFrame(out, index=range(len(table)), dtype=object)


def require_columns(table: pd.DataFrame, names: Iterable[str], what: str) -> None:
    missing = sorted(set(names) - set(table.columns))
    if missing:
        raise StudyInputError(f"The {what} table lacks the columns {missing}.")


def identity(
    table: pd.DataFrame, name: str, what: str, *, required: bool = False
) -> list[str | None]:
    """One identity column as exact text, None where there is no id.

    Raises:
        StudyInputError: An id has no single text, whole numbers stand beside
            text (``1`` and ``001`` could be one or two ids), or a required id
            is missing.
    """
    if name not in table:
        if required:
            require_columns(table, [name], what)
        return [None] * len(table)
    values = table[name].tolist()
    kinds = [
        None
        if v is None
        else "text"
        if isinstance(v, str)
        else "number"
        if isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
        else "other"
        for v in values
    ]
    if "other" in kinds or {"text", "number"} <= set(kinds):
        raise StudyInputError(
            f"{name} in the {what} table is not plain text in "
            f"{rows_text(k in ('other', 'number') for k in kinds)}: the original id "
            "cannot be known. Write this column as text, for example with "
            "astype(str) before any missing value is added."
        )
    if required and None in kinds:
        raise StudyInputError(
            f"{name} in the {what} table is missing in "
            f"{rows_text(k is None for k in kinds)}."
        )
    return [None if v is None else str(v) for v in values]


def label(table: pd.DataFrame, name: str) -> list[str | None]:
    """One optional text column that is no id; null words are missing."""
    if name not in table:
        return [None] * len(table)
    return [
        None if v is None or str(v).strip().lower() in NULL_WORDS else str(v)
        for v in table[name]
    ]


def flag(table: pd.DataFrame, name: str, what: str) -> list[bool | None]:
    """One optional yes-or-no column.

    Raises:
        StudyInputError: A cell is neither true, false nor missing.
    """
    words = {"true": True, "false": False, "1": True, "0": False}
    words |= {"1.0": True, "0.0": False}
    texts = label(table, name)
    wrong = [t is not None and t.strip().lower() not in words for t in texts]
    if any(wrong):
        raise StudyInputError(
            f"{name} in the {what} table is neither true nor false in "
            f"{rows_text(wrong)}."
        )
    return [None if t is None else words[t.strip().lower()] for t in texts]
