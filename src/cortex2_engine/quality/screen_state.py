"""When the screen is known to be on or off.

Screen events mark changes only. The state between two events is known unless
it lasts too long to be believed. Any other time is unknown, never "off".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OFF, ON, UNKNOWN = 0, 1, 2
STATE_NAMES = {OFF: "off", ON: "on", UNKNOWN: "unknown"}

# Order of events that share one time.
_EVENT_ORDER = {"screen_on": 0, "screen_off": 1, "lock": 2, "unlock": 3}
_ON_EVENTS = ["screen_on", "unlock"]


def screen_intervals(
    events: pd.DataFrame,
    *,
    max_on_ms: int,
    max_off_ms: int,
    first_event_is_change: bool = True,
) -> pd.DataFrame:
    """
    Turns canonical screen events into intervals with a known state.

    Events whose type is unknown are ignored. A longer state than the given
    limits usually means that an event is missing, so it is left out.

    A state starts at the first of its events. A repeated event does not
    start it again. Events cut to a period first can lose the state that the
    period begins with: say so with first_event_is_change.

    Parameters
    ----------
    first_event_is_change
        False if earlier events may exist that are not given. The first
        event may then repeat a state that began before, so the first state
        is left out.

    Returns
    -------
    pandas.DataFrame
        start_ms, end_ms and state (0 off, 1 on), sorted, not overlapping.
    """
    used = events[events["event"].isin(_EVENT_ORDER)]
    if used.empty:
        return pd.DataFrame({"start_ms": [], "end_ms": [], "state": []}, dtype="int64")
    table = pd.DataFrame(
        {
            "time": used["timestamp_ms"].to_numpy(dtype="int64"),
            "order": used["event"].map(_EVENT_ORDER).to_numpy(dtype="int64"),
            "on": used["event"].isin(_ON_EVENTS).to_numpy(),
        }
    )
    table = table.drop_duplicates().sort_values(["time", "order"])
    is_on = table["on"].to_numpy()
    changed = np.append(True, is_on[1:] != is_on[:-1])
    times, is_on = table["time"].to_numpy()[changed], is_on[changed]
    length = np.diff(times)
    longest = np.where(is_on[:-1], max_on_ms, max_off_ms)
    known = (length > 0) & (length <= longest)
    if not first_event_is_change:
        known[:1] = False
    return pd.DataFrame(
        {
            "start_ms": times[:-1][known],
            "end_ms": times[1:][known],
            "state": is_on[:-1][known].astype("int64"),
        }
    )


def state_at(times_ms, intervals: pd.DataFrame) -> np.ndarray:
    """Returns OFF, ON or UNKNOWN at each time."""
    times = np.asarray(times_ms, dtype="int64")
    result = np.full(len(times), UNKNOWN, dtype="int64")
    if intervals.empty:
        return result
    starts = intervals["start_ms"].to_numpy()
    ends = intervals["end_ms"].to_numpy()
    place = np.searchsorted(starts, times, side="right") - 1
    known = (place >= 0) & (times < ends[np.maximum(place, 0)])
    result[known] = intervals["state"].to_numpy()[place[known]]
    return result
