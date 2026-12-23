"""
The events of structures over the variables of the class circuit of a relational
circuit.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
    RelationalProbabilisticCircuit,
)
from krrood.random_events.product_algebra import Event, SimpleEvent

# %% the events of structures


@dataclass(kw_only=True)
class ClassCircuitStructures:
    """
    States structures as events over the class circuit of a relational circuit.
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
        variables = list(self.circuit.class_probabilistic_circuit.variables)
        return (
            SimpleEvent.from_data(
                {
                    variable: variable.make_value(value=[value])
                    for name, part_classes in structure.items()
                    for variable, value in self.circuit.collection_distribution_templates[
                        name
                    ]
                    .relation.position_values(
                        part_classes=part_classes,
                        positions=self.circuit.collection_distribution_templates[
                            name
                        ].positions,
                    )
                    .items()
                }
            )
            .as_composite_set()
            .fill_missing_variables_pure(variables=variables)
        )
