"""
Errors of RoboKudo's utilities.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass

from robokudo.exceptions import RoboKudoError

# %% running a tree until enough analyses succeeded


@dataclass(kw_only=True)
class NegativeExpectedSuccessCount(RoboKudoError, ValueError):
    """
    Raised when a tree is asked to run until a negative number of distinct successful
    common analysis structures exist.
    """

    expected_count: int
    """
    The number of successful common analysis structures that was asked for.
    """

    def error_message(self) -> str:
        return (
            f"The expected number of successful common analysis structures is "
            f"{self.expected_count}, but it must not be negative."
        )

    def suggest_correction(self) -> str:
        return "ask for zero or more successful common analysis structures."


@dataclass(kw_only=True)
class ExpectedSuccessCountNotReached(RoboKudoError, TimeoutError):
    """
    Raised when a tree reaches its tick limit before the expected number of distinct
    successful common analysis structures exist.
    """

    expected_count: int
    """
    The number of successful common analysis structures that was asked for.
    """

    reached_count: int
    """
    The number of successful common analysis structures that existed at the tick limit.
    """

    tick_count: int
    """
    The number of ticks after which the tree was stopped.
    """

    def error_message(self) -> str:
        return (
            f"Expected {self.expected_count} successful common analysis structures, "
            f"got {self.reached_count} after {self.tick_count} ticks."
        )

    def suggest_correction(self) -> str:
        return (
            "raise the tick limit, or check why the pipeline does not produce enough "
            "successful common analysis structures."
        )
