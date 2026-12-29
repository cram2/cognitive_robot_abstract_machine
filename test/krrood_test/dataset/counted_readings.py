"""
An instrument whose reading is computed anew, and counted, every time it is read.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(kw_only=True)
class Reading:
    """
    One reading of an instrument.
    """

    low: float
    """
    The lower value of the reading.
    """

    high: float
    """
    The higher value of the reading.
    """


@dataclass(kw_only=True)
class CountedInstrument:
    """
    An instrument that counts how often its reading is computed.
    """

    times_read: list[int] = field(default_factory=list)
    """
    One entry for every time :attr:`reading` was computed.
    """

    @property
    def reading(self) -> Reading:
        """
        The current reading, computed anew.
        """
        self.times_read.append(1)
        return Reading(low=1.0, high=2.0)
