"""
Structure learning top down: the rows and variables of a circuit are split into units
until what remains is fitted by leaves.
"""

from __future__ import annotations

# %% imports
from abc import ABC, abstractmethod
from dataclasses import dataclass

from typing_extensions import Generic, TypeVar

from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    InnerUnit,
    Unit,
)


# %% subcircuits still to learn


@dataclass(kw_only=True)
class SubcircuitToLearn:
    """
    A part of the data that a subcircuit still has to be learned for, and where that
    subcircuit attaches in the circuit.
    """

    parent: InnerUnit | None = None
    """
    The unit the subcircuit becomes a child of, ``None`` for the root of the circuit.
    """

    logarithmic_weight: float | None = None
    """
    The logarithm of the weight of the edge from a sum parent, ``None`` below a product.
    """

    def attach(self, *, unit: Unit) -> Unit:
        """
        :param unit: The unit learned for this part of the data.
        :return: The unit, added as a child of :attr:`parent`.
        """
        if self.parent is not None:
            self.parent.add_subcircuit(
                subcircuit=unit, log_weight=self.logarithmic_weight
            )
        return unit


SubcircuitToLearnType = TypeVar("SubcircuitToLearnType", bound=SubcircuitToLearn)


# %% top down learning


@dataclass(kw_only=True)
class TopDownStructureLearning(
    Generic[SubcircuitToLearnType], SubClassSafeGeneric, ABC
):
    """
    Learns the structure of a circuit top down: every subcircuit still to learn is
    either split into further subcircuits to learn or fitted by a leaf.
    """

    def learn_structure(self, *, root: SubcircuitToLearnType) -> None:
        """
        Expands the subcircuits to learn, starting at the root, until none is left.

        :param root: The whole data the circuit is learned for.
        """
        pending = [root]
        while pending:
            pending.extend(self.expand(subcircuit_to_learn=pending.pop()))

    @abstractmethod
    def expand(
        self, *, subcircuit_to_learn: SubcircuitToLearnType
    ) -> list[SubcircuitToLearnType]:
        """
        Adds the unit learned for a part of the data to the circuit.

        :param subcircuit_to_learn: The part of the data.
        :return: The parts of the data below the unit that still need a subcircuit.
        """
        raise NotImplementedError
