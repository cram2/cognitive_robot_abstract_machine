"""
Exceptions of learning the parameters of a circuit by gradient descent.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from krrood.probabilistic_models.exceptions import ProbabilisticModelException


# %% exceptions


@dataclass(kw_only=True)
class UnscheduledOptimizerError(ProbabilisticModelException, ValueError):
    """
    Exception raised when a learning rate schedule is given for an optax optimizer whose
    learning rate cannot be changed during training.
    """

    def error_message(self) -> str:
        return (
            "The learning rate of the optimizer cannot be changed between steps, so a "
            "learning rate schedule cannot reduce it."
        )

    def suggest_correction(self) -> str:
        return (
            "Build the optimizer with optax.inject_hyperparams, for example "
            "optax.inject_hyperparams(optax.adam)(learning_rate=1e-2)."
        )


@dataclass(kw_only=True)
class MultivariateInputDropoutError(ProbabilisticModelException, TypeError):
    """
    Exception raised when dropout at inputs meets an input layer whose nodes are over
    several variables at once, which marginalizing one variable of a row cannot drop.
    """

    layer_type: type
    """
    The type of the input layer.
    """

    def error_message(self) -> str:
        return (
            f"Dropout at inputs marginalizes the input distributions of one variable, "
            f"but the nodes of {self.layer_type.__name__} are over several variables."
        )

    def suggest_correction(self) -> str:
        return (
            "Keep every input with an input keep probability of one, or use univariate "
            "input layers."
        )


@dataclass(kw_only=True)
class KeepProbabilityError(ProbabilisticModelException, ValueError):
    """
    Exception raised when a keep probability of dropout is not in the interval (0, 1].
    """

    keep_probability: float
    """
    The keep probability that is out of range.
    """

    def error_message(self) -> str:
        return (
            f"A keep probability of dropout must be in (0, 1], got "
            f"{self.keep_probability}."
        )

    def suggest_correction(self) -> str:
        return "Give every keep probability a value above zero and at most one."
