"""Measure identities of the accelerometer study workflow.

A measure id is stable across records. Eleven ids are the selectors of
``features.FEATURES`` and are computed by ``acc_intensity_features``. One more,
:data:`ORIGINAL_JERK`, is the study's historical LAMP replay
(``study/replay.py``). Three jerk identities stay separate:

* ``original_jerk``: replay on delivered rows, before any validity mask.
* ``jerk_lamp_native_5hz``: the same pair rule on processed pairs in segments.
* ``jerk_native_5hz``: duration-weighted jerk on normal pairs.

The four reporting measures are the default selection. Weighted jerk stays
available by id and is outside that default.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from types import MappingProxyType

from cortex2_engine.accelerometer.features import FEATURES

ORIGINAL_JERK = "original_jerk"

#: The four reporting measures, in display order.
REPORTING_MEASURES = (
    ORIGINAL_JERK,
    "vector_magnitude_native_5hz",
    "enmo_native_5hz",
    "mad_uniform_5hz",
)

_DISPLAY = {
    ORIGINAL_JERK: "Original Jerk",
    "jerk_lamp_native_5hz": "Processed LAMP Jerk",
    "jerk_native_5hz": "Weighted Jerk",
    "vector_magnitude_native_5hz": "Vector Magnitude",
    "mad_uniform_5hz": "MAD",
    "enmo_uniform_5hz": "Uniform ENMO",
    "hpfvm_uniform_5hz": "HPFVM",
    "sma_dynamic_uniform_5hz": "Dynamic SMA",
    "jerk_all_pairs_native_5hz": "All-pair Jerk",
    "mad_native_5hz": "Native MAD",
    "enmo_native_5hz": "ENMO",
    "sma_demeaned_uniform_5hz": "Demeaned SMA",
}


@dataclass(frozen=True)
class Measure:
    """One selectable measure.

    Attributes:
        measure_id: Stable id used in requests, tables and products.
        display_name: Name for reports.
        unit: Unit of the epoch value.
        source: ``replay`` (``study/replay.py``) or ``package``
            (``acc_intensity_features``).
        input: ``raw`` (delivered rows), ``native`` or ``grid``.
        role: The package role, or ``reporting_replay`` for the replay.
    """

    measure_id: str
    display_name: str
    unit: str
    source: str
    input: str
    role: str


def _registry() -> dict[str, Measure]:
    out = {
        ORIGINAL_JERK: Measure(
            ORIGINAL_JERK,
            _DISPLAY[ORIGINAL_JERK],
            "g/s",
            "replay",
            "raw",
            "reporting_replay",
        )
    }
    # The reporting measures first, in display order; then package order.
    for key in (*REPORTING_MEASURES[1:], *FEATURES):
        unit, source, role = FEATURES[key]
        out[key] = Measure(key, _DISPLAY[key], unit, "package", source, role)
    return out


#: measure id -> :class:`Measure`: the four reporting measures, then package order.
MEASURES = MappingProxyType(_registry())

#: Study extractor column -> measure id: the twelve fields of the historical
#: all-field mask (``private`` study script ``summarize.KEYS``, in its order).
HISTORICAL_FIELDS = MappingProxyType(
    {
        "original": ORIGINAL_JERK,
        "lamp": "jerk_lamp_native_5hz",
        "jerk": "jerk_native_5hz",
        "vm": "vector_magnitude_native_5hz",
        "enmo": "enmo_native_5hz",
        "mad": "mad_uniform_5hz",
        "hpfvm": "hpfvm_uniform_5hz",
        "sma": "sma_dynamic_uniform_5hz",
        "all_pairs": "jerk_all_pairs_native_5hz",
        "enmo_grid": "enmo_uniform_5hz",
        "mad_native": "mad_native_5hz",
        "demeaned": "sma_demeaned_uniform_5hz",
    }
)


def resolve_measures(request: str | Sequence[str] | None) -> tuple[str, ...]:
    """Returns the requested measure ids in registry order.

    Registry order is the four reporting measures, then package order.

    Args:
        request: One id, a sequence of ids, or None for the four reporting
            measures.

    Raises:
        ValueError: An empty request or an unknown id.
    """
    if request is None:
        return REPORTING_MEASURES
    names = [request] if isinstance(request, str) else list(request)
    if not names or not all(isinstance(n, str) for n in names):
        raise ValueError("measures must hold one or more measure ids")
    unknown = sorted(set(names) - set(MEASURES))
    if unknown:
        raise ValueError(f"Unknown measures {unknown}. Choose from {list(MEASURES)}")
    return tuple(m for m in MEASURES if m in set(names))
