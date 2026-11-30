"""
Exceptions of learning circuits with :class:`LearnSumProductNetwork`.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from krrood.probabilistic_models.exceptions import ProbabilisticModelException


# %% exceptions


@dataclass(kw_only=True)
class NoRestartsError(ProbabilisticModelException, ValueError):
    """
    Exception raised when the clustering of rows is configured to start no clustering,
    so it could choose none.
    """

    restarts: int
    """
    The number of restarts configured.
    """

    def error_message(self) -> str:
        return f"The clustering of rows has {self.restarts} restarts."

    def suggest_correction(self) -> str:
        return "Configure at least one restart."
