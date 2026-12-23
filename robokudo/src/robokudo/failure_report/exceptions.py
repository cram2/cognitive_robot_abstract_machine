"""
The failures of writing failure reports.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass

from krrood.exceptions import DataclassException

# %% Failure dumps


@dataclass(kw_only=True)
class DumpBudgetExceeded(DataclassException):
    """
    A value of a failure dump takes more bytes than are left for the dump.
    """

    remaining_bytes: int
    """
    How many bytes were left for the dump.
    """

    def error_message(self) -> str:
        return f"The value takes more than the {self.remaining_bytes} bytes left for the dump."

    def suggest_correction(self) -> str:
        return "Raise the maximum dump size of the failure reporter to dump it whole."


@dataclass(kw_only=True)
class FailedToPickleBefore(DataclassException):
    """
    A value of a failure dump holds a part that failed to pickle before.
    """

    type_name: str
    """
    The qualified name of the type of the part.
    """

    def error_message(self) -> str:
        return f"A part of type {self.type_name} failed to pickle before."

    def suggest_correction(self) -> str:
        return "Make the part picklable to dump it whole."
