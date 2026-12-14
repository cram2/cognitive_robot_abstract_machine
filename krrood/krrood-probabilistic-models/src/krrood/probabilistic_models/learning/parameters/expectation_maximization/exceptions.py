"""
Exceptions of learning the parameters of a circuit by expectation maximization.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from krrood.random_events.variable import Variable
from typing_extensions import TYPE_CHECKING

from krrood.probabilistic_models.exceptions import ProbabilisticModelException

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_model import ProbabilisticModel


# %% exceptions


@dataclass(kw_only=True)
class StartingCircuitVariablesMismatchError(ProbabilisticModelException, ValueError):
    """
    Exception raised when a fit is given other variables than those of the circuit it
    starts from.
    """

    circuit_variables: frozenset[Variable]
    """
    The variables of the starting circuit.
    """

    given_variables: frozenset[Variable]
    """
    The variables the fit was given.
    """

    def error_message(self) -> str:
        return (
            f"The fit was given the variables "
            f"{sorted(variable.name for variable in self.given_variables)}, but the "
            f"starting circuit is over "
            f"{sorted(variable.name for variable in self.circuit_variables)}."
        )

    def suggest_correction(self) -> str:
        return (
            "Give no variables, or the variables of the starting circuit, or start from "
            "a circuit over the given variables."
        )


@dataclass(kw_only=True)
class UnsupportedLayerError(ProbabilisticModelException, TypeError):
    """
    Exception raised when tensorized expectation maximization is asked to learn a
    circuit with a layer whose parameters it cannot learn.
    """

    layer_type: type
    """
    The type of the layer that cannot be learned.
    """

    def error_message(self) -> str:
        return (
            f"Expectation maximization cannot learn the parameters of a "
            f"{self.layer_type.__name__}."
        )

    def suggest_correction(self) -> str:
        return (
            "Learn circuits whose layers with parameters are sum and Gaussian layers, "
            "or train the circuit by gradient descent."
        )


@dataclass(kw_only=True)
class UnsupportedLeafDistributionError(ProbabilisticModelException, TypeError):
    """
    Exception raised when a leaf distribution cannot be learned from weighted rows.
    """

    distribution: ProbabilisticModel
    """
    The distribution that cannot be learned.
    """

    def error_message(self) -> str:
        return (
            f"Leaf distributions of type {type(self.distribution).__name__} cannot be "
            f"learned from weighted rows."
        )

    def suggest_correction(self) -> str:
        return "Use untruncated Gaussian, discrete or symbolic leaf distributions."


@dataclass(kw_only=True)
class MomentumOutOfRangeError(ProbabilisticModelException, ValueError):
    """
    Exception raised when the running average of the statistics is given a momentum that
    does not weigh the past against the new statistics.
    """

    momentum: float
    """
    The momentum given.
    """

    def error_message(self) -> str:
        return (
            f"The momentum of the statistics is {self.momentum}, outside of the "
            f"interval from zero, included, to one, excluded."
        )

    def suggest_correction(self) -> str:
        return (
            "Give a momentum of at least zero and less than one, 0.9 as in the "
            "experiments of Anemone."
        )
