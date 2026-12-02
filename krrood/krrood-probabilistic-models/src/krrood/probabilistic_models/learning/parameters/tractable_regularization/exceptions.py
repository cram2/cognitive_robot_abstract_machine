"""
Exceptions of the tractable regularization of probabilistic circuits.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from krrood.probabilistic_models.exceptions import ProbabilisticModelException


# %% exceptions


@dataclass(kw_only=True)
class UnsupportedEntropyLayerError(ProbabilisticModelException, TypeError):
    """
    Exception raised when the entropy of a circuit is asked for and one of its layers
    has no closed form entropy.
    """

    layer_type: type
    """
    The type of the layer without a closed form entropy.
    """

    def error_message(self) -> str:
        return f"The entropy of a {self.layer_type.__name__} has no closed form here."

    def suggest_correction(self) -> str:
        return (
            "Regularize the entropy of circuits made of sum and product layers over "
            "discrete layers with dense tables and Gaussian layers."
        )


@dataclass(kw_only=True)
class UnsupportedSofteningLayerError(ProbabilisticModelException, TypeError):
    """
    Exception raised when the data of a circuit is to be softened and one of its
    discrete layers stores its probabilities in a table that cannot be softened.
    """

    table_type: type
    """
    The type of the table that cannot be softened.
    """

    def error_message(self) -> str:
        return f"The data of a discrete layer with a {self.table_type.__name__} cannot be softened."

    def suggest_correction(self) -> str:
        return "Store the discrete layers of the circuit in dense probability tables."


@dataclass(kw_only=True)
class KeepProbabilityOutOfRangeError(ProbabilisticModelException, ValueError):
    """
    Exception raised when the probability that a softened value keeps its state is not
    between zero and one.
    """

    keep_probability: float
    """
    The probability that was given.
    """

    def error_message(self) -> str:
        return (
            f"The probability that a softened value keeps its state is "
            f"{self.keep_probability}, not between zero and one."
        )

    def suggest_correction(self) -> str:
        return "Soften with a keep probability between zero and one."


@dataclass(kw_only=True)
class NegativeEntropyStrengthError(ProbabilisticModelException, ValueError):
    """
    Exception raised when the weight of the entropy in a regularized objective is
    negative.
    """

    strength: float
    """
    The weight that was given.
    """

    def error_message(self) -> str:
        return f"The weight of the entropy is {self.strength}, which is negative."

    def suggest_correction(self) -> str:
        return "Regularize with a strength of zero or more."
