"""
The parts a query states for a relation, and the structures of the relation they allow.
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from collections.abc import (
    Collection,
    Mapping,
    Sequence,
)
from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING, Any

from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.query.stated_values import SequencePattern
from krrood.parametrization.feature_extraction.collection_association import (
    CollectionAssociation,
    EmptyPosition,
)
from krrood.parametrization.random_variable_generation import (
    RandomVariableGeneration,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.open_structure_limits import (
    OpenStructureLimits,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structures.part_class_sequences import (
    PartClassSequences,
)
from krrood.random_events.product_algebra import Event
from krrood.random_events.variable import Variable

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_circuit.groundable_circuit import (
        GroundableCircuit,
    )
    from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
        CollectionDistributionTemplate,
    )


# %% the parts a query states for a relation


@dataclass(kw_only=True)
class StatedParts(ABC):
    """
    The parts a query states for a relation, among which ``...`` stands for any number
    of further parts, of any class the relation was fitted on.
    """

    parts: list[Any]
    """
    The stated parts, in order; ``[...]`` for a relation the query does not state.
    """

    template: CollectionDistributionTemplate
    """
    The fitted template of the relation, with the variables of its positions.
    """

    class_circuit: GroundableCircuit
    """
    The fitted circuit of the owner class, which gives every structure its probability.
    """

    field_generation: RandomVariableGeneration
    """
    What gives the value of a part no query states, from the pattern of its class.
    """

    @classmethod
    def from_query(
        cls,
        *,
        query: Match,
        template: CollectionDistributionTemplate,
        class_circuit: GroundableCircuit,
        field_generation: RandomVariableGeneration,
    ) -> StatedParts:
        """
        :param query: A query of the owner class whose unstated fields are generated.
        :param template: The fitted template of the relation.
        :param class_circuit: The fitted circuit of the owner class.
        :param field_generation: What gives the value of a part no query states.
        :return: The parts the query states for the relation.
        """
        stated_parts = (
            StatedSequence if template.relation.is_ordered else StatedCollection
        )
        return stated_parts(
            parts=list(template.relation.stated_parts_in(query=query)),
            template=template,
            class_circuit=class_circuit,
            field_generation=field_generation,
        )

    @property
    def is_open(self) -> bool:
        """
        Whether the relation may have parts besides the stated ones.
        """
        return any(part is ... for part in self.parts)

    @abstractmethod
    def structure_parts(self, *, part_classes: Sequence[type]) -> list[Any] | None:
        """
        :param part_classes: The classes of the parts of a structure of the relation,
            in order.
        :return: The parts of that structure, each at its position: every stated part,
            and a pattern of its class for every other part; ``None`` if the stated
            parts do not allow the structure.
        """

    @property
    def enumerated_set_type(self) -> type | None:
        """
        The type of the collection the relation holds if it has no order, so that
        :meth:`structure_parts` gives its parts an order of their own; ``None`` for a
        relation that is ordered or of one part.
        """
        relation = self.template.relation
        if relation.is_ordered or relation.holds_one_part:
            return None
        return frozenset if relation.wrapped_field.container_type is frozenset else set

    def value_of_parts(self, *, parts: Collection[Any]) -> Any:
        """
        :param parts: The parts of a structure of the relation.
        :return: What the field of the relation holds for them: the parts, as a tuple if
            it declares one, or the one part of a relation of one part, ``None`` if it
            has none.
        """
        relation = self.template.relation
        if relation.holds_one_part:
            return next(iter(parts), None)
        if issubclass(relation.wrapped_field.container_type, tuple):
            return tuple(parts)
        return parts

    @property
    def stated_part_classes(self) -> list[type]:
        """
        The class of every stated part, in order.
        """
        return [
            CollectionAssociation.concrete_part_class(part=part)
            for part in self.parts
            if part is not ...
        ]

    def allowed_structures_event(self, *, limits: OpenStructureLimits) -> Event:
        """
        :param limits: How many parts a relation left open may have.
        :return: The event over the positions of the relation that holds for exactly
            the structures the stated parts allow.
        """
        if not set(self.stated_part_classes) <= set(
            self.template.relation.part_classes
        ):
            return self.template.event_union(events=[])
        return self.allowed_structures_event_of_fitted_classes(limits=limits)

    @abstractmethod
    def allowed_structures_event_of_fitted_classes(
        self, *, limits: OpenStructureLimits
    ) -> Event:
        """
        :param limits: How many parts a relation left open may have.
        :return: The :meth:`allowed_structures_event` of stated parts that are all of
            classes the relation was fitted on.
        """

    def part_classes_of_values(self, *, values: Mapping[Variable, Any]) -> list[type]:
        """
        :param values: The class at every position of the relation, keyed by its
            variable.
        :return: The classes of the parts, up to the first empty position.
        """
        return list(
            itertools.takewhile(
                lambda value: value is not EmptyPosition.PAST_THE_LAST_PART,
                (values[position] for position in self.template.position_variables),
            )
        )

    @staticmethod
    def copied_part(*, part: Any) -> Any:
        """
        :param part: A stated part, or ``...``.
        :return: An unresolved copy of a pattern without conditions, also in the
            patterns nested in it; any other part itself, since a pattern with
            conditions is copied when they are taken from it.
        """
        if not isinstance(part, Match) or part._has_conditions_to_take_:
            return part
        return part._pattern_copy_(replaced_values={})

    def generated_part(self, *, part_class: type) -> Any:
        """
        :param part_class: The class of a part no query states.
        :return: The value of the part :attr:`field_generation` gives for the pattern of
            its class, which states none of its fields.
        """
        return self.field_generation.value_of_generated_part(
            part=Match(_factory_=part_class)()
        )


@dataclass(kw_only=True)
class StatedSequence(StatedParts):
    """
    The parts a query states for an ordered relation, where every ``...`` stands for
    further parts at its place, as in ``[a(WindUp)(), ...]`` for the structures that
    begin with a wind-up.
    """

    def structure_parts(self, *, part_classes: Sequence[type]) -> list[Any] | None:
        """
        The first ``...`` takes as few parts as it can.

        Every stated pattern after it is copied, since its position differs between the
        structures.
        """
        stated_before_ellipsis = list(
            itertools.takewhile(lambda part: part is not ..., self.parts)
        )
        return self.aligned_parts(
            parts=[
                *stated_before_ellipsis,
                *(
                    self.copied_part(part=part)
                    for part in self.parts[len(stated_before_ellipsis) :]
                ),
            ],
            part_classes=list(part_classes),
        )

    def aligned_parts(
        self, *, parts: list[Any], part_classes: list[type]
    ) -> list[Any] | None:
        """
        :param parts: Stated parts, among them ``...``.
        :param part_classes: The classes of the parts the stated parts are aligned with.
        :return: The parts, as :meth:`structure_parts` gives them.
        """
        if not parts:
            return None if part_classes else []
        first, *rest = parts
        if first is not ...:
            if (
                not part_classes
                or CollectionAssociation.concrete_part_class(part=first)
                is not part_classes[0]
            ):
                return None
            tail = self.aligned_parts(parts=rest, part_classes=part_classes[1:])
            return None if tail is None else [first, *tail]
        for number_of_generated_parts in range(len(part_classes) + 1):
            tail = self.aligned_parts(
                parts=rest, part_classes=part_classes[number_of_generated_parts:]
            )
            if tail is not None:
                return [
                    *(
                        self.generated_part(part_class=part_class)
                        for part_class in part_classes[:number_of_generated_parts]
                    ),
                    *tail,
                ]
        return None

    def allowed_structures_event_of_fitted_classes(
        self, *, limits: OpenStructureLimits
    ) -> Event:
        """
        A stated part fixes the class at its position, counted from the start before the
        first ``...`` and from the end after the last one.
        """
        stated = SequencePattern(elements=self.parts).stated_elements_by_position
        numbers_of_parts = (
            range(len(stated), self.template.maximum_number_of_parts + 1)
            if self.is_open
            else [len(self.parts)]
        )
        return self.template.event_union(
            events=[
                self.template.sequence_event(
                    classes_at_positions=[
                        self.admitted_part_classes(
                            index=index, number_of_parts=number_of_parts, stated=stated
                        )
                        for index in range(number_of_parts)
                    ]
                )
                for number_of_parts in numbers_of_parts
                if number_of_parts <= self.template.maximum_number_of_parts
                and limits.allows_number_of_parts(number_of_parts=number_of_parts)
            ]
        )

    def admitted_part_classes(
        self, *, index: int, number_of_parts: int, stated: Mapping[int, Any]
    ) -> list[type]:
        """
        :param index: A position of a structure of the relation.
        :param number_of_parts: How many parts the structure has.
        :param stated: The stated parts, keyed as
            :attr:`~krrood.entity_query_language.query.stated_values.SequencePattern.stated_elements_by_position`
            gives them.
        :return: The class of the part stated at the position, or every class of the
            relation if none is.
        """
        part = stated.get(index, stated.get(index - number_of_parts))
        if part is None:
            return list(self.template.relation.part_classes)
        return [CollectionAssociation.concrete_part_class(part=part)]


@dataclass(kw_only=True)
class StatedCollection(StatedParts):
    """
    The parts a query states for an unordered relation, where a ``...`` allows further
    parts besides them.
    """

    def structure_parts(self, *, part_classes: Sequence[type]) -> list[Any] | None:
        """
        The parts come in the order the structure has them in, every stated pattern
        copied, since the query matched it as an element of a set; one with conditions
        is copied when its conditions are taken from it.
        """
        stated = [self.copied_part(part=part) for part in self.parts if part is not ...]
        remaining = list(part_classes)
        for part in stated:
            part_class = CollectionAssociation.concrete_part_class(part=part)
            if part_class not in remaining:
                return None
            remaining.remove(part_class)
        if remaining and not self.is_open:
            return None
        return [
            *stated,
            *(self.generated_part(part_class=part_class) for part_class in remaining),
        ]

    def allowed_structures_event_of_fitted_classes(
        self, *, limits: OpenStructureLimits
    ) -> Event:
        """
        The parts of an unordered relation take its positions in the order of its part
        classes, so every number of parts of every class is one sequence; those the
        class circuit gives no probability are left out.
        """
        stated = self.stated_part_classes
        positions_left = self.template.maximum_number_of_parts - len(stated)
        largest_addition = positions_left if self.is_open else min(0, positions_left)
        sequences = [
            [*stated, *added]
            for number_added in range(largest_addition + 1)
            if limits.allows_number_of_parts(number_of_parts=len(stated) + number_added)
            for added in itertools.combinations_with_replacement(
                self.template.relation.part_classes, number_added
            )
        ]
        return (
            PartClassSequences(template=self.template, sequences=sequences)
            .without_impossible_sequences(class_circuit=self.class_circuit)
            .sequences_event
        )
