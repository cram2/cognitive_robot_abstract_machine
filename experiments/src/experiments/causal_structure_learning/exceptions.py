"""
Exceptions of the causal structure learning benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from experiments.causal_structure_learning.datasets import DatasetSpecification
    from experiments.causal_structure_learning.external_learners import (
        ExternalProgram,
    )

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


@dataclass(kw_only=True)
class RegimesNeedRandomDiscreteGraphs(DataclassException, ValueError):
    """
    Raised when a dataset of several regimes is asked for from a network or with a
    continuous mechanism; the benchmark draws regimes for random graphs with a discrete
    mechanism only.
    """

    specification: DatasetSpecification
    """
    The dataset asked for.
    """

    def error_message(self) -> str:
        return (
            "Datasets of several regimes are drawn from random graphs with a discrete "
            f"mechanism, which {self.specification.key} is not."
        )

    def suggest_correction(self) -> str:
        return (
            "Ask for several regimes on a random graph with the noisy-or or the "
            "categorical mechanism."
        )


@dataclass(kw_only=True)
class DeterministicNodesNeedRandomContinuousGraphs(DataclassException, ValueError):
    """
    Raised when deterministic nodes are asked for from a network or with a discrete
    mechanism; the benchmark makes nodes deterministic in random graphs with a
    continuous mechanism only.
    """

    specification: DatasetSpecification
    """
    The dataset asked for.
    """

    def error_message(self) -> str:
        return (
            "Deterministic nodes are drawn in random graphs with a continuous "
            f"mechanism, which {self.specification.key} is not."
        )

    def suggest_correction(self) -> str:
        return (
            "Ask for deterministic nodes on a random graph with a linear or a "
            "nonlinear additive mechanism."
        )


@dataclass(kw_only=True)
class TooFewNodesWithParents(DataclassException, ValueError):
    """
    Raised when no random graph drawn has as many observed nodes with parents as are to
    be made deterministic.
    """

    specification: DatasetSpecification
    """
    The dataset asked for.
    """

    attempts: int
    """
    How many graphs were drawn.
    """

    def error_message(self) -> str:
        return (
            f"None of {self.attempts} random graphs drawn for {self.specification.key} "
            f"had {self.specification.deterministic_count} observed nodes with parents "
            "to make deterministic."
        )

    def suggest_correction(self) -> str:
        return "Ask for fewer deterministic nodes, or draw denser or larger graphs."


# %% external learners


@dataclass(kw_only=True)
class ExternalLearnerFailed(DataclassException, RuntimeError):
    """
    Raised when an external program that learns a graph ends with an error.
    """

    program: ExternalProgram
    """
    The program that failed.
    """

    output: str
    """
    The end of the program's error output.
    """

    def error_message(self) -> str:
        return f"The program {self.program} names failed:\n{self.output}"

    def suggest_correction(self) -> str:
        return "Check that the program runs on its own, and read its error output."
