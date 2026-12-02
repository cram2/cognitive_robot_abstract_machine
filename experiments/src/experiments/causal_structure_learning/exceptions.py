"""
Exceptions of the causal structure learning benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException

# %% drawing a dataset


@dataclass(kw_only=True)
class NoGraphWithEnoughHiddenCauses(DataclassException, ValueError):
    """
    Raised when no random graph drawn has enough nodes with two or more children to
    hide.
    """

    hidden_count: int
    """
    How many nodes were to be hidden.
    """

    node_count: int
    """
    How many nodes the graphs had.
    """

    attempts: int
    """
    How many graphs were drawn.
    """

    def error_message(self) -> str:
        return (
            f"None of {self.attempts} random graphs over {self.node_count} nodes had "
            f"{self.hidden_count} nodes that each keep two children when hidden."
        )

    def suggest_correction(self) -> str:
        return "Hide fewer nodes, or draw denser or larger graphs."
