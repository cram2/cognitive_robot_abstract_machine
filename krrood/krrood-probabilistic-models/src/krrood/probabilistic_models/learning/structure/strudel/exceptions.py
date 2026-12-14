"""
Exceptions of learning circuits with :class:`Strudel`.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from krrood.random_events.variable import Variable

from krrood.probabilistic_models.exceptions import ProbabilisticModelException


# %% exceptions


@dataclass(kw_only=True)
class ValueOutsideDomainError(ProbabilisticModelException, ValueError):
    """
    Exception raised when Strudel meets a symbolic value that is not in the domain of
    its variable.
    """

    variable: Variable
    """
    The variable.
    """

    row: int
    """
    The first row holding a value outside the domain.
    """

    def error_message(self) -> str:
        return (
            f"Row {self.row} holds a value of {self.variable.name} that is not in its "
            f"domain."
        )

    def suggest_correction(self) -> str:
        return "Include every value of every split in the domain of its variable."
