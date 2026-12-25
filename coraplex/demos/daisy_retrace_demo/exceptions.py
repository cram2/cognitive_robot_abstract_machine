"""
The exceptions the DAiSy retrace demo raises.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException

# %% reporting a run


@dataclass(kw_only=True)
class DemonstrationNotRun(DataclassException):
    """
    Raised when what a demonstration did is asked for before it built its plan.
    """

    def error_message(self) -> str:
        return "The demonstration has not built a plan yet, so nothing happened."

    def suggest_correction(self) -> str:
        return "Call run on the demonstration first."
