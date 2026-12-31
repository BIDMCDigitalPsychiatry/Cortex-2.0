"""Reads requested analysis windows, for any sensor.

==========================  ==================================================
Column                      Meaning
==========================  ==================================================
``window_id``               required; exact text
``start_ms``, ``end_ms``    whole UTC milliseconds, or
``start_utc``, ``end_utc``  ISO 8601 with an offset; both forms must agree
``episode_id`` and the      whose window it is; at least one of
owner columns               ``episode_id``, ``enrollment_id``,
                            ``participant_id``, ``source_participant_id``
``start_inclusive``,        optional; only half-open windows are accepted
``end_inclusive``
``min_eligible_days``       optional number, 0 or more; missing means that the
                            window asks for no minimum of its own
==========================  ==================================================

Bounds are kept as requested. Clipping to an episode happens later and never
changes them. Columns that are not listed have no effect and stay columns of the
table, so a table that was read once can be read again with the same result and
is checked again in full. :func:`window_metadata` puts them into one text for
records.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from cortex2_engine.io.study_tables import (
    StudyInputError,
    identity,
    is_missing,
    label,
    read_input_table,
    rows_text,
)
from cortex2_engine.windows.bounds import (
    NaivePolicy,
    check_half_open,
    check_order,
    endpoint,
)
from cortex2_engine.windows.identity import OWNER_COLUMNS

WHAT = "analysis window"
KEYS = (*OWNER_COLUMNS, "episode_id")
#: Columns of a table that was read, before those without a meaning here.
COLUMNS = (*KEYS, "window_id", "start_ms", "end_ms", "min_eligible_days")
_TIMES = ("start_ms", "end_ms", "start_utc", "end_utc")
_KNOWN = {
    *KEYS,
    *_TIMES,
    "window_id",
    "start_inclusive",
    "end_inclusive",
    "min_eligible_days",
}


def load_analysis_windows(
    source: str | Path | pd.DataFrame, *, naive: NaivePolicy = "reject"
) -> tuple[pd.DataFrame, int]:
    """Reads and checks an analysis window table.

    Args:
        source: A ``.csv`` or ``.parquet`` file, or a DataFrame.
        naive: What an instant without an offset means (``windows.bounds``).

    Returns:
        A table with :data:`KEYS`, ``window_id``, ``start_ms``, ``end_ms``,
        ``min_eligible_days`` and every other column as it was; and the number
        of times without an offset that were read as UTC.

    Raises:
        StudyInputError: The file or a value cannot be used, a required key is
            missing, a window is empty or reversed, or a ``window_id`` is
            repeated for one owner.
    """
    raw = read_input_table(source, WHAT)
    out = pd.DataFrame(index=raw.index)
    for name in KEYS:
        out[name] = pd.Series(identity(raw, name, WHAT), dtype=object)
    out["window_id"] = identity(raw, "window_id", WHAT, required=True)
    n_naive = 0
    for name in ("start", "end"):
        values, n = endpoint(raw, name, WHAT, naive=naive)
        n_naive += n
        missing = [v is None for v in values]
        if any(missing) or not {f"{name}_ms", f"{name}_utc"} & set(raw.columns):
            where = f" in {rows_text(missing)}" if any(missing) else ""
            raise StudyInputError(
                f"The {WHAT} table has no {name}_ms or {name}_utc{where}."
            )
        out[f"{name}_ms"] = pd.Series(values, dtype="int64")
    start, end = out["start_ms"].tolist(), out["end_ms"].tolist()
    check_order(start, end, WHAT)
    check_half_open(raw, start, end, WHAT)
    out["min_eligible_days"] = _days(raw)
    for name in _other_columns(raw):
        out[name] = raw[name]
    owners = out[["episode_id", *OWNER_COLUMNS[2:]]]
    nobody = owners.isna().all(axis=1)
    if nobody.any():
        raise StudyInputError(
            f"The {WHAT} table does not say whose window it is in "
            f"{rows_text(nobody)}. Give an episode_id, or a participant_id with one "
            "episode."
        )
    check_unique(out, [*KEYS, "window_id"])
    return out, n_naive


def check_unique(table: pd.DataFrame, keys: list[str]) -> None:
    """Refuses a window id that names two windows of one owner.

    Raises:
        StudyInputError: A key is repeated.
    """
    again = table.duplicated(keys, keep=False)
    if again.any():
        raise StudyInputError(
            f"A window_id of the {WHAT} table is repeated for one owner in "
            f"{rows_text(again)}. Give every window of an episode its own id."
        )


def _days(raw: pd.DataFrame) -> pd.Series:
    out, wrong = [], []
    for text in label(raw, "min_eligible_days"):
        try:
            value = math.nan if text is None else float(text)
        except ValueError:
            value = -1.0
        out.append(value)
        wrong.append(text is not None and not (math.isfinite(value) and value >= 0))
    if any(wrong):
        raise StudyInputError(
            f"min_eligible_days in the {WHAT} table is no number of 0 or more in "
            f"{rows_text(wrong)}."
        )
    return pd.Series(out, dtype="float64", index=raw.index)


def _other_columns(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if c not in _KNOWN]


def window_metadata(table: pd.DataFrame) -> pd.Series:
    """The columns without a meaning here, as one JSON object per window.

    Values are text, as a CSV file has them, so every format gives the same
    object; a missing value is null. None: the table has no such column.

    Args:
        table: From :func:`load_analysis_windows`. A column that happens to be
            named ``metadata`` is one of these columns.
    """
    names = _other_columns(table)
    if not names:
        return pd.Series([None] * len(table), dtype=object, index=table.index)
    rows = [
        {k: None if is_missing(v) else str(v) for k, v in row.items()}
        for row in table[names].to_dict("records")
    ]
    return pd.Series(
        [json.dumps(r, ensure_ascii=False) for r in rows],
        dtype=object,
        index=table.index,
    )
