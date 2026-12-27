"""
The probabilities the class circuit of a relational circuit gives structures, the
expectation of every distribution over structures grounded from it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
    RelationalProbabilisticCircuit,
)
from krrood.random_events.product_algebra import Event, SimpleEvent

# %% the probabilities of structures


@dataclass(kw_only=True)
class ClassCircuitStructures:
    """
    Reads the probabilities of structures off the class circuit of a relational circuit.
    """

    circuit: RelationalProbabilisticCircuit
    """
    The fitted relational circuit.
    """

    def structure_event(self, *, structure: dict[str, list[type]]) -> Event:
        """
        :param structure: The class of every part of some relations, in order, keyed by
            the name of the relation.
        :return: The event over every variable of the class circuit that the relations
            hold exactly these parts.
        """
        templates = self.circuit.collection_distribution_templates
        structure_event = SimpleEvent.from_data(
            {
                variable: variable.make_value(value=[value])
                for name, part_classes in structure.items()
                for variable, value in templates[name]
                .position_values(part_classes=part_classes)
                .items()
            }
        )
        return structure_event.fill_missing_variables_pure(
            variables=self.circuit.class_probabilistic_circuit.variables
        ).as_composite_set()

    def probabilities(
        self,
        *,
        structures: list[dict[str, list[type]]],
        condition: Event | None = None,
    ) -> npt.NDArray[np.float64]:
        """
        :param structures: Structures, as :meth:`structure_event` takes them.
        :param condition: A condition on the variables of the class circuit.
        :return: The probability of every structure given that one of them holds and
            the condition does.
        """
        class_circuit = self.circuit.class_probabilistic_circuit
        events = [self.structure_event(structure=structure) for structure in structures]
        if condition is not None:
            condition = condition.fill_missing_variables_pure(
                variables=class_circuit.variables
            )
            events = [event & condition for event in events]
        result = np.array([class_circuit.probability(event=event) for event in events])
        return result / result.sum()
