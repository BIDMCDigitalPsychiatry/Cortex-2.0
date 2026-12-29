"""Accounts for every source row that a reader handles."""

from dataclasses import dataclass


@dataclass
class ReadAudit:
    """
    Row counts for one request, added up over files and chunks.

    rows_read = rows_without_time + rows_outside_interval + rows_yielded
    """

    rows_read: int = 0
    rows_without_time: int = 0
    rows_outside_interval: int = 0
    rows_yielded: int = 0

    def add(
        self,
        *,
        rows_read: int,
        rows_without_time: int,
        rows_outside_interval: int,
        rows_yielded: int,
    ) -> None:
        self.rows_read += int(rows_read)
        self.rows_without_time += int(rows_without_time)
        self.rows_outside_interval += int(rows_outside_interval)
        self.rows_yielded += int(rows_yielded)
