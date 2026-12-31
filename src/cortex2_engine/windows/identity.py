"""Three keys that must not stand in for one another.

=================  ==========================  ==============================
Key                Names                       Unique within
=================  ==========================  ==============================
``enrollment_id``  one person's enrollment     a study; one participant each
``episode_id``     one bounded episode         a study; includes both bounds
``window_id``      one requested analysis      one episode, or one row's
                   window                      declared owner before linking
=================  ==========================  ==============================

One enrollment can have several episodes: its UTC days and its local study days
are two episodes with two ids. One episode can have many windows. So an equal
``enrollment_id`` says whose data it is and never that two time ranges are the
same.

``episode_id`` comes from ``canonical.episodes.make_episode_id`` and is not
changed here. ``window_id`` is always supplied; none is made up.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd

from cortex2_engine.io.products import digest
from cortex2_engine.io.study_tables import StudyInputError, rows_text

#: Columns of a table that can say whose row it is.
OWNER_COLUMNS = (
    "study_id",
    "source_platform",
    "participant_id",
    "source_participant_id",
    "enrollment_id",
)
#: How an enrollment id is known.
EXPLICIT, DERIVED, INSUFFICIENT = "explicit", "derived", "insufficient_evidence"


def check_enrollment_owners(
    studies: list[str | None],
    enrollments: list[str | None],
    participants: list[str],
    what: str,
) -> None:
    """Refuses an enrollment id that two participants of one study have.

    A participant may have several enrollments, and an enrollment several
    episodes. The same id in another study is another enrollment.

    Raises:
        StudyInputError: An enrollment has two participants.
    """
    owner: dict[tuple, str] = {}
    wrong = [
        e is not None and owner.setdefault((s, e), p) != p
        for s, e, p in zip(studies, enrollments, participants, strict=True)
    ]
    if any(wrong):
        raise StudyInputError(
            f"An enrollment_id in the {what} table belongs to two participants in "
            f"{rows_text(wrong)}. Give every enrollment its own id."
        )


def enrollment_keys(
    *,
    study_id: str,
    source_platform: str,
    participants: list[str],
    sources: list[str],
    starts: list[str],
    explicit: list[str | None],
    what: str,
) -> pd.DataFrame:
    """The enrollment id of every row of a study window table.

    An id in the table is kept. Without one, an id is derived only for a
    participant with a single row, from the study, platform, participant,
    source identity and the start *as the study wrote it*. Neither the row
    order, a file, a sensor, a device nor the converted bounds enter, so the
    clock policy does not change it.

    A participant with several rows may have enrolled again or have one
    enrollment in parts. The table cannot tell, so no id is derived. Such rows
    can be processed, but nothing can be linked to them by enrollment or by
    participant alone.

    Args:
        starts: Start date or instant of each row, as given.
        explicit: The table's own ``enrollment_id``, None where there is none.

    Returns:
        ``enrollment_id`` (None where unknown) and ``enrollment_evidence``.

    Raises:
        StudyInputError: One enrollment id is given to two participants.
    """
    count = Counter(participants)
    ids, evidence = [], []
    for given, person, source, start in zip(
        explicit, participants, sources, starts, strict=True
    ):
        if given is not None:
            ids.append(given)
            evidence.append(EXPLICIT)
        elif count[person] == 1:
            key = digest([study_id, source_platform, person, source, start])
            ids.append(f"enr_{key[:16]}")
            evidence.append(DERIVED)
        else:
            ids.append(None)
            evidence.append(INSUFFICIENT)
    # The final ids: a derived one must not be another person's explicit one.
    check_enrollment_owners([study_id] * len(ids), ids, participants, what)
    return pd.DataFrame(
        {
            "enrollment_id": pd.Series(ids, dtype=object),
            "enrollment_evidence": pd.Series(evidence, dtype=object),
        }
    )
