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
