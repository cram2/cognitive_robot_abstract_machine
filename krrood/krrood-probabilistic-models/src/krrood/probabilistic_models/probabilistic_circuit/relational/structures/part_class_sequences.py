"""
Sequences of the classes of the parts of a relation, each one structure of it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from typing_extensions import TYPE_CHECKING, Self

from krrood.probabilistic_models.probabilistic_model import EventsOverVariables
from krrood.random_events.product_algebra import Event, SimpleEvent
from krrood.random_events.set import SetElement

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_circuit.groundable_circuit import (
        GroundableCircuit,
    )
    from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
        CollectionDistributionTemplate,
    )

# %% structures of one relation


@dataclass(kw_only=True)
class PartClassSequences:
    """
    Different structures of one relation, each the classes of its parts in order.
    """

    template: CollectionDistributionTemplate
    """
    The fitted template of the relation, which has a position for every part.
    """

    sequences: Sequence[Sequence[type]]
    """
    The classes of the parts of every structure.
    """

    def without_impossible_sequences(self, *, class_circuit: GroundableCircuit) -> Self:
        """
        :param class_circuit: The circuit of the owner class.
        :return: The structures the circuit gives a probability.
        """
        if not self.sequences:
            return self
        [log_likelihoods] = class_circuit.log_likelihoods_under_marginals(
            event_groups=[
                EventsOverVariables(
                    variables=self.template.position_variables,
                    events=np.array(
                        [
                            self.template.position_value_indices(part_classes=sequence)
                            for sequence in self.sequences
                        ]
                    ),
                )
            ]
        )
        return replace(
            self,
            sequences=[
                sequence
                for sequence, log_likelihood in zip(self.sequences, log_likelihoods)
                if log_likelihood > -np.inf
            ],
        )

    @property
    def sequences_event(self) -> Event:
        """
        The event over the positions of the relation that it has one of the structures.
        """
        if not self.sequences:
            return self.template.event_union(events=[])
        domain = self.template.position_variables[0].domain
        value_of_class = {
            element: SetElement.from_index(
                index=index, all_elements=domain.all_elements
            ).as_composite_set()
            for element, index in domain.element_indices.items()
        }
        return Event.from_simple_sets(
            *(
                SimpleEvent.from_data(
                    {
                        position: value_of_class[value]
                        for position, value in self.template.position_values(
                            part_classes=sequence
                        ).items()
                    }
                )
                for sequence in self.sequences
            )
        )
