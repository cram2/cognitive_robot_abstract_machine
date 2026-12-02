"""
Exceptions of learning sparse circuits by pruning and growing.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from krrood.probabilistic_models.exceptions import ProbabilisticModelException


# %% exceptions


@dataclass(kw_only=True)
class PrunedFractionOutOfRangeError(ProbabilisticModelException, ValueError):
    """
    Exception raised when the share of the sum edges that pruning removes is not between
    zero and one.
    """

    pruned_fraction: float
    """
    The share that was given.
    """

    def error_message(self) -> str:
        return (
            f"The share of the sum edges to prune is {self.pruned_fraction}, "
            f"not between zero and one."
        )

    def suggest_correction(self) -> str:
        return "Prune a share of the sum edges between zero and one."
