"""Small synthetic checks for the daily inactivity boundary rules."""

import numpy as np
import pandas as pd

from cortex2_engine.accelerometer import inactive_duration, preprocess

START = int(pd.Timestamp("2024-01-01T04:00:00Z").timestamp() * 1000)


def record(t, x=0.0):
    return preprocess(
        pd.DataFrame(
            {"timestamp_ms": START + t, "x": x, "y": 0.0, "z": 1.0, "unit": "g"}
        )
    )


def test_breaks_and_screen_clipping():
    t = np.delete(np.arange(0, 20000, 200), 40)
    pre = record(t)
    screen = pd.DataFrame(
        {
            "timestamp_ms": START + np.array([500, 900, 10500, 13200, 17000]),
            "event": ["screen_off", "lock", "unlock", "screen_off", "screen_on"],
        }
    )
    result = inactive_duration(pre, tz_name="UTC", screen=screen)
    day = result.days.iloc[0]
    assert day.observed_ms == 19400
    assert day.inactive_duration_ms == 11600
    assert day.screen_off_inactive_duration_ms == 7300
    assert day.screen_off_observed_ms == 13400
    assert result.bouts.duration_ms.tolist() == [7800, 11600, 7300, 2300, 3800]
    capped = inactive_duration(
        pre, tz_name="UTC", screen=screen, max_screen_gap_ms=5000
    ).days.iloc[0]
    assert capped.screen_off_inactive_duration_ms == 3800
    assert capped.inactive_duration_ms == 11600


def test_observed_zero_and_unknown_screen():
    t = np.arange(0, 20000, 200)
    pre = record(t, np.arange(len(t)) % 2)
    day = inactive_duration(pre, tz_name="UTC").days.iloc[0]
    assert day.inactive_duration_ms == 0 and day.observed_ms == 19800
    assert pd.isna(day.screen_off_inactive_duration_ms)
    events = pd.DataFrame(
        {
            "timestamp_ms": START + np.array([100, 200, 200, 300, 400, 500, 600, 700]),
            "event": [
                "screen_off",
                "screen_on",
                "lock",
                "unlock",
                "screen_off",
                "unknown",
                "screen_on",
                "screen_off",
            ],
        }
    )
    assert (
        inactive_duration(
            pre, tz_name="UTC", screen=events
        ).days.screen_off_observed_ms.sum()
        == 0
    )


def test_local_boundary_splits_pair_and_motion_ends_bout():
    t = np.arange(-9900, 10000, 200)
    result = inactive_duration(record(t, (t > 5000).astype(float)), tz_name="UTC")
    assert result.days.observed_ms.tolist() == [9900, 9900]
    assert result.days.inactive_duration_ms.tolist() == [9900, 4900]
    assert result.days.bout_count.tolist() == [1, 2]
