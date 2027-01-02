"""
Distributions over the structures a query allows.
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import (
    Iterator,
    Sequence,
)
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from typing_extensions import TYPE_CHECKING

from krrood.entity_query_language.query.match import Match
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.alternatives import (
    StructureAlternative,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.exceptions import (
    StructureOfNoAlternativeError,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.open_structure_limits import (
    OpenStructureLimits,
    StructureSelectionProgress,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.part_positions import (
    PartClasses,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.stated_structures import (
    SampledStructure,
    WeightedStructure,
)
from krrood.random_events.variable import (HasVariables, Symbolic)

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_circuit.groundable_circuit import (
        GroundableCircuit,
    )


# %% distributions over structures


@dataclass(kw_only=True)
class StructureDistribution(ABC):
    """
    The structures a query allows, to be sampled by their probabilities.
    """

    @abstractmethod
    def sample_structures(self, *, number_of_samples: int) -> list[SampledStructure]:
        """
        :param number_of_samples: How many structures to sample.
        :return: Every structure sampled at least once, with how often.
        """

    @abstractmethod
    def most_probable_structures(
        self, *, limits: OpenStructureLimits | None = None
    ) -> list[WeightedStructure]:
        """
        :param limits: How many of the structures to give; all of them if ``None``.
        :return: The possible structures, most probable first, each weighed by the log
            of its probability.
        """

    def most_probable_structure(self) -> Match:
        """
        :return: The query of the structure of the highest probability.
        """
        return self.most_probable_structures(
            limits=OpenStructureLimits(maximum_number_of_structures=1)
        )[0].query


@dataclass(kw_only=True)
class CircuitStructureDistribution(StructureDistribution, HasVariables):
    """
    The distribution over the structures a query allows, as a circuit over the class of
    the part at every position of every relation, with the alternatives of the query
    that give every structure its query.
    """

    circuit: GroundableCircuit
    """
    The distribution over the classes at the positions of every relation; a position
    past the last part of its relation holds
    :attr:`~krrood.parametrization.feature_extraction.collection_association.EmptyPosition.PAST_THE_LAST_PART`.
    """

    alternatives: list[StructureAlternative]
    """
    The alternatives of the query; every structure of :attr:`circuit` is one of exactly
    one of them.
    """

    @cached_property
    def variables(self) -> list[Symbolic]:
        """
        The variables of :attr:`circuit`, in the order of the columns of its samples.
        """
        return list(self.circuit.variables)

    def structure_of_sample(
        self, *, sample: Sequence[float], log_weight: float = 0.0
    ) -> WeightedStructure:
        """
        :param sample: A sample of :attr:`circuit`.
        :param log_weight: The log of the probability of its structure.
        :return: The structure, built by the alternative it is one of.
        :raises StructureOfNoAlternativeError: If it is one of no alternative.
        """
        values = {
            variable: variable.domain.all_elements[int(value)]
            for variable, value in zip(self.variables, sample)
        }
        for index, alternative in enumerate(self.alternatives):
            structure = alternative.structure(values=values)
            if structure is not None:
                structure.log_weight = log_weight
                structure.alternative_index = index
                return structure
        raise StructureOfNoAlternativeError(
            part_classes=PartClasses(
                {
                    name: stated.part_classes_of_values(values=values)
                    for name, stated in self.alternatives[0].stated_parts.items()
                }
            )
        )

    def sample_structures(self, *, number_of_samples: int) -> list[SampledStructure]:
        sample_counts = Counter(
            tuple(sample.tolist())
            for sample in self.circuit.sample(number_of_samples=number_of_samples)
        )
        return [
            self.structure_of_sample(sample=sample).to_sample(
                number_of_samples=number_of_samples
            )
            for sample, number_of_samples in sample_counts.items()
        ]

    def structures_by_probability(self) -> Iterator[WeightedStructure]:
        """
        :return: The possible structures, most probable first, each weighed by the log
            of its probability and built only when it is reached.
        """
        samples = np.array(
            list(
                dict.fromkeys(
                    sample
                    for simple_set in self.circuit.support.simple_sets
                    for sample in itertools.product(
                        *(
                            [
                                element.element_index
                                for element in simple_set[variable].simple_sets
                            ]
                            for variable in self.variables
                        )
                    )
                )
            )
        )
        log_probabilities = np.asarray(
            self.circuit.log_likelihood(events=samples.astype(float))
        )
        order = np.argsort(-log_probabilities, kind="stable")
        for index in order[log_probabilities[order] > -np.inf]:
            yield self.structure_of_sample(
                sample=samples[index], log_weight=float(log_probabilities[index])
            )

    def most_probable_structures(
        self, *, limits: OpenStructureLimits | None = None
    ) -> list[WeightedStructure]:
        if limits is None:
            return list(self.structures_by_probability())
        progress = StructureSelectionProgress(limits=limits)
        structures = []
        for structure in self.structures_by_probability():
            if progress.is_complete:
                break
            structures.append(structure)
            progress.count_structure(
                probability=float(np.exp(structure.log_weight)), is_possible=True
            )
        return structures


@dataclass(kw_only=True)
class EnumeratedStructureDistribution(StructureDistribution):
    """
    Structures weighed one by one, among them structures that differ only in those of
    their parts.
    """

    structures: list[WeightedStructure]
    """
    The structures, each weighed by the log of its probability.
    """

    def sample_structures(self, *, number_of_samples: int) -> list[SampledStructure]:
        numbers_of_samples = np.random.multinomial(
            number_of_samples,
            np.exp([structure.log_weight for structure in self.structures]),
        )
        return [
            structure.to_sample(number_of_samples=int(number_of_samples))
            for structure, number_of_samples in zip(self.structures, numbers_of_samples)
            if number_of_samples
        ]

    def most_probable_structures(
        self, *, limits: OpenStructureLimits | None = None
    ) -> list[WeightedStructure]:
        structures = sorted(
            self.structures, key=lambda structure: structure.log_weight, reverse=True
        )
        if limits is None:
            return structures
        return structures[
            : limits.number_of_structures_to_keep(
                probabilities=np.exp([structure.log_weight for structure in structures])
            )
        ]
