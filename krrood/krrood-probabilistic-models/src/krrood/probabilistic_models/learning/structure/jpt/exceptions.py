"""
Exceptions of learning a joint probability tree.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

from krrood.probabilistic_models.exceptions import ProbabilisticModelException


# %% exceptions


@dataclass(kw_only=True)
class JointProbabilityTreeNotInstalledError(ProbabilisticModelException):
    """
    Raised when a joint probability tree is built without the ``jpt`` extra installed.
    """

    def error_message(self) -> str:
        return "Joint probability trees need the pyjpt library, which is not installed."

    def suggest_correction(self) -> str:
        return (
            'Install it with `pip install "krrood-probabilistic-models[jpt]"`, or pass '
            "another learning method."
        )
