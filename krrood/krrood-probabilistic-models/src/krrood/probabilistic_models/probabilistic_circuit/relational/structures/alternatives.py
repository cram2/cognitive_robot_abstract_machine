"""
The alternatives of a query, each with the structures it allows.
"""

from __future__ import annotations

from collections.abc import (
    Mapping,
    Sequence,
)
from dataclasses import dataclass

from typing_extensions import Any, Self, TypeAlias

from krrood.class_diagrams.values_by_field import ValuesByField
from krrood.entity_query_language.operators.core_logical_operators import (
    OR,
    flatten_operands,
)
from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.query.query import MatchedEntity
from krrood.parametrization.feature_extraction.collection_association import (
    EmptyPosition,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.conditions import (
    StructureConditionTranslator,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.exceptions import (
    AlternativeIsNotAPatternError,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.open_structure_limits import (
    OpenStructureLimits,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.part_positions import (
    PartClasses,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.stated_parts import (
    StatedParts,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.stated_structures import (
    WeightedStructure,
)
from krrood.random_events.product_algebra import Event, SimpleEvent
from krrood.random_events.variable import Variable

# %% the alternatives of a query

PatternOrAlternatives: TypeAlias = Match | OR
"""
A query as it is asked: one pattern, or several of which an instance matches one.
"""


@dataclass(kw_only=True)
class PatternAlternatives:
    """
    The patterns of which an instance a query allows matches one.
    """

    patterns: list[Match]
    """
    The patterns, at least one.
    """

    @classmethod
    def from_query(cls, *, query: PatternOrAlternatives) -> Self:
        """
        :param query: A pattern, or alternatives of them.
        :return: The patterns of the alternatives.
        :raises AlternativeIsNotAPatternError: If an alternative is not a pattern.
        """
        if isinstance(query, Match):
            return cls(patterns=[query])
        patterns = []
        for alternative in flatten_operands(query, OR):
            if isinstance(alternative, Match):
                patterns.append(alternative)
                continue
            if (
                not isinstance(alternative, MatchedEntity)
                or alternative._match_ is None
            ):
                raise AlternativeIsNotAPatternError(alternative=alternative)
            patterns.append(alternative._match_)
        return cls(patterns=patterns)


@dataclass(kw_only=True)
class StructureAlternative:
    """
    An alternative of a query, with the parts it states for every relation and its
    conditions.
    """

    query: Match
    """
    The pattern of the alternative.
    """

    stated_parts: ValuesByField[StatedParts]
    """
    The parts the alternative states for every relation, keyed by its name.
    """

    condition_translator: StructureConditionTranslator
    """
    The translator of the alternative's conditions.
    """

    @property
    def states_its_structure(self) -> bool:
        """
        Whether the alternative states the parts of every relation, every relation in
        order, and has no conditions, so that it is the query of its one structure.
        """
        return not self.query._where_conditions_ and not any(
            stated.is_open or not stated.template.relation.is_ordered
            for stated in self.stated_parts.values()
        )

    def allowed_structures_event(self, *, limits: OpenStructureLimits) -> Event:
        """
        :param limits: How many parts a relation left open may have.
        :return: The event over the positions of every relation that holds for exactly
            the structures the stated parts allow.
        """
        return Event.intersection(
            events=[
                stated.allowed_structures_event(limits=limits)
                for stated in self.stated_parts.values()
            ]
        )

    def condition_event(self, *, variables: Sequence[Variable]) -> Event:
        """
        :param variables: The variables of the class circuit.
        :return: The event over the variables that holds where the conditions can hold;
            a condition on a position past the last one holds only for an empty part.
        """
        if self.condition_translator.conditions_root is None:
            return SimpleEvent.universal_event(variables=variables).as_composite_set()
        kept = [
            self.simple_set_on_circuit(simple_set=simple_set, variables=variables)
            for simple_set in self.condition_translator.translated_event.simple_sets
        ]
        return Event.union(
            events=(
                event.fill_missing_variables_pure(variables=variables)
                for event in kept
                if event is not None
            ),
            variables=variables,
        )

    def simple_set_on_circuit(
        self, *, simple_set: SimpleEvent, variables: Sequence[Variable]
    ) -> Event | None:
        """
        :param simple_set: A simple set of the event of the conditions.
        :param variables: The variables of the class circuit.
        :return: The event over the variables where the simple set can hold, which
            holds only where every part whose parameter it constrains is there;
            ``None`` if it holds for no structure the class circuit models.
        """
        if not all(
            simple_set[variable].contains(item=EmptyPosition.PAST_THE_LAST_PART)
            for variable in simple_set.variables
            if variable in self.condition_translator.positions
            and variable not in variables
        ):
            return None
        constraints = [
            (variable, values)
            for variable, values in simple_set.items()
            if variable in variables
        ]
        for variable in simple_set.variables:
            position = self.condition_translator.parameter_positions.get(variable)
            if position is None or not simple_set.constrains(variable=variable):
                continue
            template = self.stated_parts[position.relation_name].template
            if position.minimum_number_of_parts > template.maximum_number_of_parts:
                return None
            part = template.position_variables[position.minimum_number_of_parts - 1]
            present = part.make_value(value=list(template.relation.part_classes))
            constraints.append((part, present))
        return SimpleEvent.from_constraints(constraints=constraints).as_composite_set()

    @property
    def query_without_parts(self) -> Match:
        """
        A copy of the :attr:`query` without its conditions and without any part, which
        states the same values for the owner.
        """
        return self.query._pattern_copy_(
            replaced_values={
                name: stated.value_of_parts(parts=[])
                for name, stated in self.stated_parts.items()
                if name in self.query._kwargs_
            },
            satisfied_conditions=self.query._conditions_beyond_implied_domains_,
        )

    @property
    def is_open(self) -> bool:
        """
        Whether the alternative allows more than one structure.
        """
        return any(stated.is_open for stated in self.stated_parts.values())

    @property
    def has_part_with_literal(self) -> bool:
        """
        Whether a part the alternative states has a literal value for a field.
        """
        return any(
            isinstance(part, Match) and part._states_a_literal_
            for stated in self.stated_parts.values()
            for part in stated.parts
        )

    def needs_parameter_models(self, *, variables: Sequence[Variable]) -> bool:
        """
        :param variables: The variables of the class circuit.
        :return: Whether the conditions constrain a parameter the class circuit does not
            model, such as one of a part, which only the model of the parameters of a
            structure gives a probability.
        """
        return any(
            variable not in variables
            for variable in self.condition_translator.parameter_positions
        )

    def structure(self, *, values: Mapping[Variable, Any]) -> WeightedStructure | None:
        """
        :param values: The class at every position of every relation, keyed by its
            variable.
        :return: The structure with its query and the condition on its parameters;
            ``None`` if it is not one of this alternative.
        """
        part_classes = PartClasses(
            {
                name: stated.part_classes_of_values(values=values)
                for name, stated in self.stated_parts.items()
            }
        )
        parts = {
            name: stated.structure_parts(part_classes=part_classes[name])
            for name, stated in self.stated_parts.items()
        }
        if any(
            relation_parts is None for relation_parts in parts.values()
        ) or not self.condition_translator.admits(part_classes=part_classes):
            return None
        query = (
            self.query
            if self.states_its_structure
            else self.query._pattern_copy_(
                replaced_values={
                    name: stated.value_of_parts(parts=parts[name])
                    for name, stated in self.stated_parts.items()
                },
                satisfied_conditions=self.query._conditions_beyond_implied_domains_,
                enumerated_set_types={
                    name: stated.enumerated_set_type
                    for name, stated in self.stated_parts.items()
                    if stated.enumerated_set_type is not None
                },
            )
        )
        return WeightedStructure(
            query=query,
            part_classes=part_classes,
            parameter_condition=self.condition_translator.parameter_condition(
                part_classes=part_classes
            ),
        )
