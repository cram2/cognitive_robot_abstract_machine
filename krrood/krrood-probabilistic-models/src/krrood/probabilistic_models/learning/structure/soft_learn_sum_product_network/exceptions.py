"""
Exceptions of learning circuits with :class:`SoftLearnSumProductNetwork`.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from krrood.probabilistic_models.exceptions import ProbabilisticModelException


# %% exceptions


@dataclass(kw_only=True)
class NoClustersError(ProbabilisticModelException, ValueError):
    """
    Exception raised when a soft clustering of rows is configured to have no cluster, so
    no row could have a share in one.
    """

    number_of_clusters: int
    """
    The number of clusters configured.
    """

    def error_message(self) -> str:
        return f"The soft clustering of rows has {self.number_of_clusters} clusters."

    def suggest_correction(self) -> str:
        return "Configure at least one cluster."
