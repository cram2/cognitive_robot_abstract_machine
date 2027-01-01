"""
Exceptions of learning a circuit from data, whether its structure or its parameters.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from krrood.random_events.variable import Variable

from krrood.probabilistic_models.exceptions import ProbabilisticModelException


# %% exceptions


@dataclass(kw_only=True)
class UnknownValuesError(ProbabilisticModelException, ValueError):
    """
    Exception raised when a learner that needs the value of every variable in every row
    is given rows with unknown values.
    """

    variables: list[Variable]
    """
    The variables whose value is unknown in at least one row.
    """

    def error_message(self) -> str:
        return (
            f"The rows to learn from have unknown values of the variables "
            f"{[variable.name for variable in self.variables]}."
        )

    def suggest_correction(self) -> str:
        return (
            "Remove or fill in the rows with unknown values, or learn the parameters of "
            "a layered circuit by expectation maximization, which integrates unknown "
            "values out."
        )
