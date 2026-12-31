"""Persistent retrospective GPS place/home reference shared by Cortex workflows.

References are per participant and built once from the union of configured raw
sources. Never silently fall back to re-clustering a different source window.
"""
from pathlib import Path
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd

REFERENCE_ROOT = Path(os.environ.get(
    "CORTEX2_PLACE_REFERENCE_DIR",
    "/shared/Digital Clinic/cortex2_outputs/digital_clinic/"
    "feature_reliability/shared_place_reference_v1",
))
SCHEMA_VERSION = 1
TABLE_NAMES = ("assignments.parquet", "places.parquet")


class PlaceReferenceError(ValueError):
    """A reference that cannot be used. The text names no person and no path."""


def _folder(participant_id, root=None):
    name = str(participant_id)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Unsafe participant identifier for reference directory")
    return Path(root or REFERENCE_ROOT) / name


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_reference(participant_id, assignments, places, home, dates,
                   *, root=None, compatibility_multiplier=1.0, source_names=()):
    folder = _folder(participant_id, root)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Reference already exists; refusing overwrite: {folder}")
    required = {"date", "place_candidate_id", "duration_ms", "episode_start_ms", "episode_end_ms"}
    if not required.issubset(assignments.columns):
        raise ValueError(f"Assignments lack {sorted(required - set(assignments.columns))}")
    if assignments["date"].isna().any():
        raise ValueError("Null dates in persistent reference")
    unique_dates = sorted({str(d) for d in dates})
    if not set(assignments["date"].astype(str)).issubset(unique_dates):
        raise ValueError("Assignment dates outside reference coverage")
    folder.mkdir(parents=True, exist_ok=False)
    assignments.to_parquet(folder / "assignments.parquet", index=False)
    places.to_parquet(folder / "places.parquet", index=False)
    def native(x):
        if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
            return None
        if isinstance(x, np.generic):
            return x.item()
        return x
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "participant_id": str(participant_id),
        "scope": "retrospective_union_of_configured_raw_sources",
        "dates": unique_dates,
        "compatibility_multiplier": compatibility_multiplier,
        "source_names": list(source_names),
        "home": {k: native(v) for k, v in home.items()},
        # Added later: a reference without it is still read.
        "sha256": {name: _sha256(folder / name) for name in TABLE_NAMES},
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    return folder


def load_reference(participant_id, *, required_dates=(), root=None):
    folder = _folder(participant_id, root)
    metadata_path = folder / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Missing shared place reference: {folder}. Build it with "
            "workflows/build_gps_shared_place_reference.py before running the workflow."
        )
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unrecognized shared place reference schema")
    if metadata.get("participant_id") != str(participant_id):
        raise ValueError("Reference participant mismatch")
    uncovered = {str(d) for d in required_dates} - set(metadata["dates"])
    if uncovered:
        raise ValueError(
            f"Shared reference for {participant_id} does not cover "
            f"requested dates: {sorted(uncovered)[:8]}. Rebuild the reference "
            "from the combined source-day manifest, not per workflow."
        )
    assignments = pd.read_parquet(folder / "assignments.parquet")
    places = pd.read_parquet(folder / "places.parquet")
    if not assignments.empty:
        if not {"date", "place_candidate_id", "duration_ms"}.issubset(assignments.columns):
            raise ValueError("Malformed saved assignments")
    return assignments, places, metadata["home"], metadata


def reference_files(participant_id, *, root=None):
    """Content digests of the three files of a reference, by name.

    Raises:
        PlaceReferenceError: A file is missing. Nothing is built instead.
    """
    folder = _folder(participant_id, root)
    names = ("metadata.json", *TABLE_NAMES)
    if not all((folder / name).is_file() for name in names):
        raise PlaceReferenceError(
            "A person has no shared place reference, or a part of it is missing. "
            "Build it with workflows/build_gps_shared_place_reference.py first. "
            "None is built or replaced here."
        )
    return {name: _sha256(folder / name) for name in names}


def load_checked_reference(
    participant_id,
    *,
    required_dates,
    scope,
    compatibility_multiplier,
    root=None,
    files=None,
):
    """:func:`load_reference` for a reference whose parts fit together.

    Beside the owner, schema and dates it checks what the reference says it was
    made from, that its stays are at its places and on its dates, that its home is
    one of them, and that its files are the ones that were saved with it. That
    the points it was made from are still the same cannot be seen from it.

    Args:
        participant_id, required_dates, root: As for :func:`load_reference`.
        scope, compatibility_multiplier: What the metadata must say.
        files: Digests of :func:`reference_files` that the content must have.

    Returns:
        Assignments, places, home, and ``verified`` or ``not_recorded``: whether
        the metadata holds digests to compare the tables with.

    Raises:
        PlaceReferenceError: It is missing, of another person or making, does not
            cover the dates, or contradicts itself.
    """

    def refuse(why):
        raise PlaceReferenceError(f"A shared place reference cannot be used: {why}.")

    files = files or reference_files(participant_id, root=root)
    try:
        assignments, places, home, metadata = load_reference(
            participant_id, required_dates=(), root=root
        )
    except (KeyError, OSError, ValueError) as error:
        raise PlaceReferenceError(
            "A shared place reference cannot be used: its metadata or tables are "
            f"unreadable, of another person or of another schema "
            f"({type(error).__name__})."
        ) from error
    if reference_files(participant_id, root=root) != files:
        refuse("it changed while it was read")
    dates = {str(d) for d in metadata["dates"]}
    n_missing = len({str(d) for d in required_dates} - dates)
    if n_missing:
        refuse(
            f"it does not cover {n_missing} requested dates. Rebuild it from the "
            "combined source days, not for one workflow"
        )
    if metadata.get("scope") != scope:
        refuse("it was made from another scope of sources")
    if metadata.get("compatibility_multiplier") != compatibility_multiplier:
        refuse("it was made with another compatibility multiplier")
    recorded = metadata.get("sha256")
    if recorded is not None and recorded != {n: files[n] for n in TABLE_NAMES}:
        refuse("its tables are not the ones that were saved with it")
    if not {"home_place_candidate_id", "home_status"} <= set(home):
        refuse("it does not say what is known of the home")
    needed = {"date", "place_candidate_id", "duration_ms"}
    if not needed <= set(assignments.columns):
        refuse("its stays lack a date, place or duration")
    if "place_candidate_id" not in places.columns:
        refuse("its places have no number")
    known = set(places["place_candidate_id"])
    if places["place_candidate_id"].duplicated().any():
        refuse("a place is listed twice")
    if not set(assignments["place_candidate_id"].dropna()) <= known:
        refuse("a stay is at a place it does not list")
    if not set(assignments["date"].astype(str)) <= dates:
        refuse("a stay is on a date it does not cover")
    if (
        home["home_status"] == "observed_or_reconstructed"
        and home["home_place_candidate_id"] not in known
    ):
        refuse("its home is no place of it")
    state = "not_recorded" if recorded is None else "verified"
    return assignments, places, home, state
