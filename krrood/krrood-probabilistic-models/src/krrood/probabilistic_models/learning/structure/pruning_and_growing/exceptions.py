"""
Exceptions of learning sparse circuits by pruning and growing.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from krrood.probabilistic_models.exceptions import ProbabilisticModelException
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)


# %% exceptions


@dataclass(kw_only=True)
class RootIsNotOneSumUnitError(ProbabilisticModelException, ValueError):
    """
    Exception raised when a circuit whose root is not a single sum unit is to be grown,
    since growing keeps the root one unit that mixes the original and the copied units
    below it.
    """

    root: Layer
    """
    The root layer of the circuit.
    """

    def error_message(self) -> str:
        return (
            f"The root of the circuit to grow is a {type(self.root).__name__} with "
            f"{self.root.number_of_nodes} units, not a single sum unit."
        )

    def suggest_correction(self) -> str:
        return "Grow a circuit whose root is a sum layer with one unit."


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
