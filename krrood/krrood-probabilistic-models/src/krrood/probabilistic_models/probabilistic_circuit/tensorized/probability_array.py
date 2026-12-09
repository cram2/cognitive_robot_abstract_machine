"""
Probabilities on an array backend whose logarithms stay differentiable where some of
them are zero.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from array_api_compat import array_namespace

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
)

# %% probability array


@dataclass(kw_only=True)
class ProbabilityArray:
    """
    Probabilities, any of which may be zero.

    The derived arrays have a zero gradient at the zero probabilities, never an
    undefined one.
    """

    probabilities: BackendArray
    """
    Probabilities of any shape, none of them negative.
    """

    @property
    def logarithms(self) -> BackendArray:
        """
        :return: The logarithm of every probability, minus infinity for zero.
        """
        namespace = array_namespace(self.probabilities)
        is_positive = self.probabilities > 0
        return namespace.where(
            is_positive,
            namespace.log(namespace.where(is_positive, self.probabilities, 1.0)),
            -namespace.inf,
        )

    @property
    def entropy_terms(self) -> BackendArray:
        """
        :return: The negated product of every probability and its logarithm, the term it
            adds to an entropy, zero for zero.
        """
        namespace = array_namespace(self.probabilities)
        is_positive = self.probabilities > 0
        return namespace.where(
            is_positive,
            -self.probabilities
            * namespace.log(namespace.where(is_positive, self.probabilities, 1.0)),
            0.0,
        )
