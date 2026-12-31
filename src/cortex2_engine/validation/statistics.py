"""Estimates with persons as the unit, and nothing where there is too little.

Values of one person belong together, whether they come from other days, other
enrollments or other random masks of one recording. An interval is made by drawing whole
persons with everything they have. With too few persons, or without any variation, the
estimate stays and the interval is null with its reason.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from cortex2_engine.features.gps_pipeline_validation import absolute_agreement_icc
from cortex2_engine.validation.config import StatisticsSettings
from cortex2_engine.validation.masks import seed_of

NO_VALUE = "no_value"
FEW = "too_few_participants_for_an_interval"
SAME = "no_variation_between_participants"
#: Persons drawn at once, so that memory does not grow with the number of draws.
_AT_ONCE = 200


@dataclass(frozen=True)
class Estimate:
    """One figure with its interval, how much it rests on, and what it lacks."""

    value: float | None
    low: float | None = None
    high: float | None = None
    n_participants: int = 0
    n_values: int = 0
    reason: str | None = None

    def row(self, statistic: str, weighting: str, unit: str, n_windows: int) -> dict:
        return {
            "statistic": statistic,
            "weighting": weighting,
            "unit": unit,
            "estimate": self.value,
            "ci_low": self.low,
            "ci_high": self.high,
            "n_participants": self.n_participants,
            "n_windows": int(n_windows),
            "n_values": self.n_values,
            "reason": self.reason,
        }


class Sampler:
    """Draws persons. The numbers rest on what is estimated and not on the order.

    Args:
        settings: Number of draws, level and fewest persons.
        seed: Start of the study's random choices.
    """

    def __init__(self, settings: StatisticsSettings, seed: int):
        self.settings, self.seed = settings, seed

    def _generator(self, name: Sequence) -> np.random.Generator:
        return np.random.default_rng(seed_of(self.seed, "draws", *name))

    def _ends(self, drawn: np.ndarray) -> tuple[float, float] | None:
        drawn = drawn[np.isfinite(drawn)]
        if len(drawn) < 0.9 * self.settings.n_bootstrap:
            return None
        tail = (1 - self.settings.confidence) / 2
        low, high = np.quantile(drawn, [tail, 1 - tail])
        return float(low), float(high)

    def means(self, values, persons, name: Sequence) -> dict[str, Estimate]:
        """The mean with every person, and with every value, counted once.

        Args:
            values: Numbers; those that are not finite are left out.
            persons: The person of each.
            name: What is estimated.
        """
        values = np.asarray(values, dtype=float)
        persons = np.asarray(persons, dtype=object)
        known = np.isfinite(values)
        values, persons = values[known], persons[known]
        if not len(values):
            nothing = Estimate(None, reason=NO_VALUE)
            return {"participant": nothing, "pooled": nothing}
        _, code = np.unique(persons.astype(str), return_inverse=True)
        n = np.bincount(code).astype(float)
        total = np.bincount(code, weights=values)
        return self._means(total, n, values.mean(), len(values), name)

    def pooled(self, totals, counts, persons, name: Sequence) -> Estimate:
        """The mean with every value counted once, from sums of the values.

        Args:
            totals, counts: Sum and number of the values of each part of the data.
            persons: The person of each part.
        """
        counts = np.asarray(counts, dtype=float)
        has = counts > 0
        if not has.any():
            return Estimate(None, reason=NO_VALUE)
        _, code = np.unique(np.asarray(persons)[has].astype(str), return_inverse=True)
        n = np.bincount(code, weights=counts[has])
        total = np.bincount(code, weights=np.asarray(totals, dtype=float)[has])
        value = total.sum() / n.sum()
        return self._means(total, n, value, int(n.sum()), name)["pooled"]

    def _means(self, total, n, pooled, n_values, name) -> dict[str, Estimate]:
        """Both means from the sum and number of the values of each person."""
        each = total / n
        found = {"participant": float(each.mean()), "pooled": float(pooled)}
        size = len(n)
        reason = FEW if size < self.settings.min_participants else None
        if reason is None and np.ptp(each) == 0:
            reason = SAME
        ends = dict.fromkeys(found)
        if reason is None:
            random, left = self._generator(name), self.settings.n_bootstrap
            drawn = {k: [] for k in found}
            while left:
                m = min(left, _AT_ONCE)
                times = random.multinomial(size, np.full(size, 1 / size), size=m)
                drawn["participant"].append(times @ each / size)
                drawn["pooled"].append((times @ total) / (times @ n))
                left -= m
            ends = {k: self._ends(np.concatenate(v)) for k, v in drawn.items()}
        out = {}
        for k, value in found.items():
            low, high = ends[k] or (None, None)
            out[k] = Estimate(value, low, high, size, n_values, reason)
        return out

    def of_persons(
        self, rows: np.ndarray, statistic: Callable[[np.ndarray], float], name
    ) -> Estimate:
        """A statistic of one row for each person, such as a rank correlation.

        A person drawn twice counts as two.
        """
        rows = np.asarray(rows, dtype=float)
        rows = rows[np.isfinite(rows).all(axis=1)]
        n = len(rows)
        if n < 3:
            return Estimate(None, None, None, n, n, "too_few_participants")
        value = statistic(rows)
        if not np.isfinite(value):
            return Estimate(None, None, None, n, n, SAME)
        if n < self.settings.min_participants:
            return Estimate(float(value), None, None, n, n, FEW)
        random = self._generator(name)
        drawn = np.array(
            [
                statistic(rows[random.integers(0, n, n)])
                for _ in range(self.settings.n_bootstrap)
            ]
        )
        low, high = self._ends(drawn) or (None, None)
        reason = None if low is not None else "too_little_variation_in_the_draws"
        return Estimate(float(value), low, high, n, n, reason)

    def of_everybody(
        self,
        rows: np.ndarray,
        statistic: Callable[[np.ndarray], float],
        name: Sequence,
        undefined: str = NO_VALUE,
    ) -> Estimate:
        """A statistic that is itself made of means of persons, such as a contrast.

        It is given for one person too. For the interval whole persons are drawn and
        everything is worked out again, so that who is in a mean can change with them.

        Args:
            rows: One row for each person, without anything missing.
            statistic: NaN where it has no meaning.
            undefined: The reason in that case.
        """
        rows = np.asarray(rows, dtype=float)
        n = len(rows)
        value = statistic(rows) if n else np.nan
        if not np.isfinite(value):
            return Estimate(None, n_participants=n, n_values=n, reason=undefined)
        if n < self.settings.min_participants:
            return Estimate(float(value), None, None, n, n, FEW)
        random = self._generator(name)
        drawn = [
            statistic(rows[random.integers(0, n, n)])
            for _ in range(self.settings.n_bootstrap)
        ]
        ends = self._ends(np.array(drawn))
        if ends is None:
            reason = "undefined_in_too_many_draws"
        else:
            reason = SAME if np.ptp(drawn) == 0 else None
        low, high = ends if reason is None else (None, None)
        return Estimate(float(value), low, high, n, n, reason)

    def change(
        self, a: np.ndarray, b: np.ndarray, block: int, name, statistic=None
    ) -> tuple[float | None, float | None, str | None]:
        """Interval of the difference of two means of days in one person.

        Days that follow each other are alike, so blocks of days are drawn and not
        single ones.

        Args:
            a, b: One row for each requested day of a period, in order: the sum of
                the day's values and how many there are, or whatever ``statistic``
                takes. A day without a value stays in its place.
            block: Days in a block.
            statistic: Rows of both periods -> difference; the difference of means
                by default.
        """
        fewest = 2 * block
        for rows in (a, b):
            if (rows[:, 1::2].sum(axis=1) > 0).sum() < max(fewest, 3):
                return None, None, "too_few_days_for_blocks"
        statistic = statistic or (lambda x, y: _mean(y) - _mean(x))
        random = self._generator(name)
        drawn = np.empty(self.settings.n_bootstrap)
        for i in range(len(drawn)):
            drawn[i] = statistic(_blocks(a, block, random), _blocks(b, block, random))
        ends = self._ends(drawn)
        if ends is None:
            return None, None, "too_little_variation_in_the_draws"
        if ends[0] == ends[1]:
            return None, None, "no_variation_between_days"
        return *ends, None


def _mean(rows: np.ndarray) -> float:
    n = rows[:, 1].sum()
    return float(rows[:, 0].sum() / n) if n else np.nan


def _blocks(rows: np.ndarray, block: int, random: np.random.Generator) -> np.ndarray:
    """As many days again, in blocks of consecutive ones that wrap at the end."""
    n = len(rows)
    starts = random.integers(0, n, -(-n // block))
    places = (starts[:, None] + np.arange(block)).ravel()[:n] % n
    return rows[places]


def rank_correlation(rows: np.ndarray) -> float:
    """Spearman's rank correlation; NaN when a column is constant."""
    x, y = (rankdata(c) for c in rows.T)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def agreement(rows: np.ndarray) -> float:
    """ICC(A,1): two-way model, absolute agreement of single values.

    Rows are persons. Without variation between them it has no meaning.
    """
    if np.ptp(rows) == 0:
        return np.nan
    return absolute_agreement_icc(rows)


def slope(x: np.ndarray, y: np.ndarray, more: np.ndarray | None = None) -> float:
    """Least squares slope of ``y`` on ``x``, all centred, beside ``more``."""
    columns = x[:, None] if more is None else np.column_stack([x, more])
    columns = columns[:, np.ptp(columns, axis=0) > 0]
    if np.ptp(x) == 0 or len(x) <= columns.shape[1]:
        return np.nan
    found, _, rank, _ = np.linalg.lstsq(columns, y, rcond=None)
    return float(found[0]) if rank == columns.shape[1] else np.nan
