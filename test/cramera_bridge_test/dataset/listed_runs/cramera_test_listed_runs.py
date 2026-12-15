"""
A source of two stored runs that imports nothing but the standard library, as a
project's own source imports nothing of cramera; the tests register it through an entry
point of a package they install for themselves.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class Entry:
    """
    A run as a listing names it.
    """

    identifier: str
    """
    The run's identifier.
    """

    task: Optional[str]
    """
    What the run did.
    """

    robot: Optional[str]
    """
    The robot that performed it.
    """

    environment: Optional[str]
    """
    The environment it was performed in.
    """


class ListedRuns:
    """
    Lists two runs of any database and replays none.
    """

    def stored_runs(self, uri: str) -> List[Entry]:
        return [
            Entry("1", "open the drawer", "PR2", "kitchen"),
            Entry("2", None, None, None),
        ]

    def replayable_run(self, uri: str, identifier: str) -> None:
        raise LookupError(identifier)
