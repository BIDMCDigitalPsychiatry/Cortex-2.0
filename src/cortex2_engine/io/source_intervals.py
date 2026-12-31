"""Reads declared source intervals: when a source could have delivered data.

The table is ``schema_specs/source_intervals.yaml``. Historical tables with
fewer columns are read too, as long as every row says which episode it is for.
The result has the columns that ``quality.source_availability`` resolves.

A missing endpoint is unknown. It is never taken from observations, from the
episode or from another row.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cortex2_engine.io.study_tables import (
    StudyInputError,
    identity,
    label,
    read_input_table,
    rows_text,
)
from cortex2_engine.windows.bounds import (
    NaivePolicy,
    check_half_open,
    check_order,
    endpoint,
    ms_array,
)
from cortex2_engine.windows.identity import OWNER_COLUMNS

WHAT = "source interval"
#: Columns with a meaning; any other column is ignored.
KEYS = (*OWNER_COLUMNS, "episode_id")


def load_source_intervals(
    source: str | Path | pd.DataFrame, *, naive: NaivePolicy = "reject"
) -> tuple[pd.DataFrame, int]:
    """Reads and checks a source interval table.

    Args:
        source: A ``.csv`` or ``.parquet`` file, or a DataFrame.
        naive: What an instant without an offset means (``windows.bounds``).

    Returns:
        A table with :data:`KEYS`, ``stream`` (None: every stream of the
        source), ``source_start_ms``, ``source_end_ms`` (None: unknown),
        ``boundary_source`` and ``provenance_file``; and the number of times
        without an offset that were read as UTC.

    Raises:
        StudyInputError: The file or a value cannot be used, a row names
            neither an episode nor an owner, or two rows declare the same key.
    """
    raw = read_input_table(source, WHAT)
    out = pd.DataFrame(index=raw.index)
    for name in KEYS:
        out[name] = pd.Series(identity(raw, name, WHAT), dtype=object)
    out["stream"] = pd.Series(label(raw, "stream"), dtype=object)
    start, n_start = endpoint(raw, "source_start", WHAT, naive=naive)
    end, n_end = endpoint(raw, "source_end", WHAT, naive=naive)
    given = {"source_start_ms", "source_start_utc", "source_end_ms", "source_end_utc"}
    if not given & set(raw.columns):
        raise StudyInputError(
            f"The {WHAT} table has no source_start or source_end column, in "
            "milliseconds (_ms) or as instants (_utc)."
        )
    check_order(start, end, WHAT)
    check_half_open(raw, start, end, WHAT)
    out["source_start_ms"], out["source_end_ms"] = ms_array(start), ms_array(end)
    for name in ("boundary_source", "provenance_file"):
        out[name] = pd.Series(label(raw, name), dtype=object)
    named = out[["episode_id", "participant_id", "source_participant_id"]]
    nobody = (named.isna().all(axis=1) & out["enrollment_id"].isna()).tolist()
    if any(nobody):
        raise StudyInputError(
            f"The {WHAT} table does not say whose interval it is in "
            f"{rows_text(nobody)}. Give an episode_id."
        )
    check_unique(out, [*KEYS, "stream"])
    return out, n_start + n_end


def check_unique(table: pd.DataFrame, keys: list[str]) -> None:
    """Refuses two rows for one episode and stream, equal or not.

    Raises:
        StudyInputError: A key is repeated.
    """
    again = table.duplicated(keys, keep=False)
    if again.any():
        raise StudyInputError(
            f"The {WHAT} table declares the same episode and stream more than once in "
            f"{rows_text(again)}. Keep one row; none is preferred."
        )
