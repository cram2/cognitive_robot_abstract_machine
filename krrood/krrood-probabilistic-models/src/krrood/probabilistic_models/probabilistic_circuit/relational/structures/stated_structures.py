"""
Structures of a relational circuit, as the queries that state them.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from krrood.entity_query_language.query.match import Match
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.part_positions import (
    PartClasses,
)
from krrood.random_events.product_algebra import Event

if TYPE_CHECKING:
    pass


# %% structures


@dataclass(kw_only=True)
class StatedStructure:
    """
    A structure as the query that states it.
    """

    query: Match
    """
    The query with the parts of every relation stated.
    """

    parameter_condition: Event | None = None
    """
    The condition the parameters of the structure satisfy, which its query does not
    state; ``None`` if there is none.
    """


@dataclass(kw_only=True)
class SampledStructure(StatedStructure):
    """
    A structure sampled from a :class:`~krrood.probabilistic_models.probabilistic_circuit.relational.structures.distributions.StructureDistribution`,
    with how often it was sampled.
    """

    number_of_samples: int
    """
    How often the structure was sampled.
    """


@dataclass(kw_only=True)
class WeightedStructure(StatedStructure):
    """
    A structure a query allows, with the log of its probability.
    """

    part_classes: PartClasses
    """
    The classes of the parts of every relation.
    """

    log_weight: float = 0.0
    """
    The log of the probability of the structure, up to a constant shared by the
    structures it is weighed against.
    """

    alternative_index: int = 0
    """
    The position of the alternative of the query the structure is one of.
    """

    def to_sample(self, *, number_of_samples: int) -> SampledStructure:
        """
        :param number_of_samples: How often the structure was sampled.
        :return: The structure as a sample.
        """
        return SampledStructure(
            query=self.query,
            parameter_condition=self.parameter_condition,
            number_of_samples=number_of_samples,
        )


@dataclass(kw_only=True)
class StructureCandidate:
    """
    A structure whose likelihood is to be computed, with the structures of those of its
    parts that the query constrains.
    """

    structure: WeightedStructure
    """
    The structure, weighed by the probability it is chosen as a candidate by.
    """

    log_prior: float
    """
    The log of the probability of the structure and of the structures of its parts
    before anything the query states about values.
    """
