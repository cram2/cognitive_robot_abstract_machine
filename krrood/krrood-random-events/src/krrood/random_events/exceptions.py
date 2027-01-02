"""
The exceptions of random events and their variables.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException

# %% variables


@dataclass(kw_only=True)
class UnknownVariableNameError(DataclassException, KeyError):
    """
    Raised if a variable is looked up by a name that none of the variables has.
    """

    name: str
    """
    The name that was looked up.
    """

    known_names: list[str]
    """
    The names of the variables.
    """

    def error_message(self) -> str:
        return f"No variable has the name {self.name}."

    def suggest_correction(self) -> str:
        return f"Use one of the names {self.known_names}, or the variable itself."
