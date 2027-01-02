"""
The patterns a query states for the parts of a structure, and the structures of these
parts.
"""

from __future__ import annotations

import dataclasses
from collections.abc import (
    Iterable,
)
from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from krrood.entity_query_language.query.match import Match
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.part_positions import (
    PartPosition,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.stated_structures import (
    StructureCandidate,
)
from krrood.random_events.product_algebra import Event

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_circuit.relational.structures.grounding import (
        StructureGrounding,
    )


# %% patterns of parts


@dataclass(kw_only=True)
class StatedPattern:
    """
    A pattern a query states for a part of one of its relations.
    """

    pattern: Match
    """
    The pattern.
    """

    position: PartPosition
    """
    The position of the pattern among the parts the query states for its relation.
    """

    name: str
    """
    The name of the part, which begins the name of each of its variables.
    """

    grounding: StructureGrounding
    """
    The grounding of the structures of the part itself.
    """

    @property
    def class_name(self) -> str:
        """
        What the names of the variables of the part begin with in its own circuit.
        """
        return self.pattern._type_.__name__

    def names_within(self, *, names: Iterable[str]) -> set[str]:
        """
        :param names: Names of variables of the owner.
        :return: Those that belong to the part, as its own circuit names them.
        """
        prefix = f"{self.name}."
        return {
            f"{self.class_name}.{name.removeprefix(prefix)}"
            for name in names
            if name.startswith(prefix)
        }

    def condition_on_owner(self, *, condition: Event) -> Event:
        """
        :param condition: A condition on variables of the part, as its own circuit names
            them.
        :return: The condition, its variables named as those of the owner are.
        """
        return condition.update_variables(
            new_variables={
                variable: dataclasses.replace(
                    variable,
                    name=self.name + variable.name.removeprefix(self.class_name),
                )
                for variable in condition.variables
            }
        )

    def is_constrained_by(self, *, names: Iterable[str]) -> bool:
        """
        :param names: The names of the variables the conditions on the owner constrain.
        :return: Whether the structure of the part depends on what the query states: the
            part has conditions, or it has an open relation and a value, values to
            choose among or a condition.
        """
        if (
            self.pattern._conditions_beyond_implied_domains_
            or self.grounding.states_conditions_of_a_part(query=self.pattern)
        ):
            return True
        return (
            bool(self.names_within(names=names))
            or self.pattern._states_a_literal_
            or self.pattern._ranges_over_values_
        ) and self.grounding.leaves_any_structure_open(query=self.pattern)


@dataclass(kw_only=True)
class PartStructureCombination:
    """
    One structure for each of some parts of a structure.
    """

    log_weight: float
    """
    The log of the probability the combination is chosen as a candidate by.
    """

    log_prior: float
    """
    The log of the probability of the combination before anything the query states.
    """

    replaced_parts: dict[PartPosition, Match] = field(default_factory=dict)
    """
    The patterns of the parts with their structures, keyed by the position of the part.
    """

    conditions: list[Event] = field(default_factory=list)
    """
    The conditions the patterns of the parts have, on the variables of the owner.
    """

    def combine_with_part(
        self, *, part: StatedPattern, candidate: StructureCandidate
    ) -> PartStructureCombination:
        """
        :param part: A further part.
        :param candidate: The structure of the part.
        :return: This combination, extended by it.
        """
        condition = candidate.structure.parameter_condition
        return PartStructureCombination(
            log_weight=self.log_weight + candidate.structure.log_weight,
            log_prior=self.log_prior + candidate.log_prior,
            replaced_parts={
                **self.replaced_parts,
                part.position: candidate.structure.query,
            },
            conditions=[
                *self.conditions,
                *(
                    []
                    if condition is None
                    else [part.condition_on_owner(condition=condition)]
                ),
            ],
        )
