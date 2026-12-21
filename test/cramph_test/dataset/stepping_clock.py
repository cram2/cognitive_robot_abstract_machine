"""
A clock tests move by hand, standing in for the wall clock.
"""

from __future__ import annotations

from dataclasses import dataclass

# %% the clock


@dataclass(kw_only=True)
class SteppingClock:
    """
    A clock that only moves when a test moves it.
    """

    now: float = 0.0
    """
    The time this clock currently reads.
    """

    def __call__(self) -> float:
        return self.now

    def advance(self, *, seconds: float) -> None:
        """
        Let `seconds` pass.
        """
        self.now += seconds
