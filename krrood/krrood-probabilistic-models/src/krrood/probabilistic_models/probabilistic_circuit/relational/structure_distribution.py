"""
The distribution over the structures a query of a relational circuit allows: which parts
of which concrete classes each relation holds, and in which order.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import itertools
import operator
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import (
    Collection,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
    Set,
)
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp
from typing_extensions import TYPE_CHECKING, Any, Self

from krrood.entity_query_language.factories import and_
from krrood.entity_query_language.operators.core_logical_operators import (
    OR,
    flatten_operands,
)
from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.query.stated_values import SequencePattern
from krrood.entity_query_language.query.query import MatchedEntity
from krrood.parametrization.parameterizer import UnderspecifiedParameters
from krrood.parametrization.pattern_variable_domains import (
    DomainObjectPoints,
    FeatureValuesOfObjects,
    ModelledChoices,
)
from krrood.parametrization.random_variable_generation import (
    RandomVariableGeneration,
    RelationGeneration,
)
from krrood.parametrization.feature_extraction.collection_association import (
    CollectionAssociation,
    EmptyPosition,
)
from krrood.utils import get_class_and_attribute_name
from krrood.probabilistic_models.probabilistic_circuit.relational.choice_weights import (
    ChoiceWeights,
    WeighedChoices,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.exceptions import (
    AlternativeIsNotAPatternError,
    CausalQueryLeavesStructureOpenError,
    ConditionOnUnmodeledParameterError,
    NoPossibleStructureError,
    SameStructureTwiceError,
    StructureOfNoAlternativeError,
    StructureParameterModelsMissingError,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.open_structure_limits import (
    OpenStructureLimits,
    StructureSelectionProgress,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.part_class_sequences import (
    PartClassSequences,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structure_conditions import (
    StructureConditionTranslator,
)
from krrood.probabilistic_models.probabilistic_model import EventsOverVariables
from krrood.probabilistic_models.query_results import LogTruncation
from krrood.random_events.product_algebra import Event, SimpleEvent
from krrood.random_events.variable import Continuous, Symbolic, Variable

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_model import (
        PartialPointType,
        ProbabilisticModel,
    )
    from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
        CollectionDistributionTemplate,
        RelationalProbabilisticCircuit,
    )

# %% structures


@dataclass(kw_only=True)
class DrawnStructure:
    """
    A structure drawn from a :class:`StructureDistribution`, with how often it was
    drawn.
    """

    query: Match
    """
    The query with the parts of every relation stated.
    """

    number_of_draws: int
    """
    How often the structure was drawn.
    """

    parameter_condition: Event | None = None
    """
    The condition the parameters of the structure satisfy, which its query does not
    state; ``None`` if there is none.
    """

    @classmethod
    def from_weighed_structure(
        cls, *, structure: WeighedStructure, number_of_draws: int
    ) -> Self:
        """
        :param structure: The structure drawn.
        :param number_of_draws: How often it was drawn.
        :return: The drawn structure.
        """
        return cls(
            query=structure.query,
            number_of_draws=number_of_draws,
            parameter_condition=structure.parameter_condition,
        )


@dataclass(kw_only=True)
class WeighedStructure:
    """
    A structure a query allows, with the log of its probability.
    """

    query: Match
    """
    The query with the parts of every relation stated.
    """

    part_classes: dict[str, list[type]]
    """
    The concrete class of every part of every relation, in order, keyed by the name of
    the relation.
    """

    parameter_condition: Event | None = None
    """
    The condition the query's conditions put on the parameters of the structure, which
    the query does not state; ``None`` if there is none.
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


@dataclass(kw_only=True)
class StructureCandidate:
    """
    A structure whose likelihood is to be computed, with the structures of those of its
    parts that the query constrains.
    """

    structure: WeighedStructure
    """
    The structure, weighed by the probability it is chosen as a candidate by.
    """

    log_prior: float
    """
    The log of the probability of the structure and of the structures of its parts
    before anything the query states about values.
    """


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

    class_circuit: ProbabilisticModel
    """
    The fitted circuit of the owner class, which gives every structure its probability.
    """

    field_generation: RandomVariableGeneration
    """
    What gives the value of a part no query states, from the pattern of its class.
    """

    @classmethod
    def from_value(
        cls,
        *,
        value: Any,
        template: CollectionDistributionTemplate,
        class_circuit: ProbabilisticModel,
        field_generation: RandomVariableGeneration,
    ) -> StatedParts:
        """
        :param value: What a query assigns a relation: its parts, the one part of a
            relation of one part, or ``...``.
        :param template: The fitted template of the relation.
        :param class_circuit: The fitted circuit of the owner class.
        :param field_generation: What gives the value of a part no query states.
        :return: The parts the value states.
        """
        if value is ...:
            parts = [...]
        elif template.relation.holds_one_part:
            parts = [] if value is None else [value]
        else:
            parts = list(value or ())
        stated_parts = (
            StatedSequence if template.relation.is_ordered else StatedCollection
        )
        return stated_parts(
            parts=parts,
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
    def positioned_collection_type(self) -> type | None:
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

    @abstractmethod
    def event(self, *, limits: OpenStructureLimits) -> Event:
        """
        :param limits: How many parts a relation left open may have.
        :return: The event over the positions of the relation that holds for exactly
            the structures the stated parts allow.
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

    def drawn_part(self, *, part_class: type) -> Any:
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
        The first ``...`` takes as few parts as it can. Every stated pattern after it is
        copied, since its position differs between the structures.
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
        for number_drawn in range(len(part_classes) + 1):
            tail = self.aligned_parts(
                parts=rest, part_classes=part_classes[number_drawn:]
            )
            if tail is not None:
                return [
                    *(
                        self.drawn_part(part_class=part_class)
                        for part_class in part_classes[:number_drawn]
                    ),
                    *tail,
                ]
        return None

    def event(self, *, limits: OpenStructureLimits) -> Event:
        """
        A stated part fixes the class at its position, counted from the start before the
        first ``...`` and from the end after the last one.
        """
        stated = SequencePattern(elements=self.parts).stated_elements_by_position
        relation = self.template.relation
        if any(
            CollectionAssociation.concrete_part_class(part=part)
            not in relation.part_classes
            for part in stated.values()
        ):
            return self.template.event_union(events=[])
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
        The parts come in the order the structure draws them in, every stated pattern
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
            *(self.drawn_part(part_class=part_class) for part_class in remaining),
        ]

    def event(self, *, limits: OpenStructureLimits) -> Event:
        """
        The parts of an unordered relation take its positions in the order of its part
        classes, so every number of parts of every class is one sequence; those the
        class circuit gives no probability are left out.
        """
        stated = Counter(
            CollectionAssociation.concrete_part_class(part=part)
            for part in self.parts
            if part is not ...
        )
        if any(
            part_class not in self.template.relation.part_classes
            for part_class in stated
        ):
            return self.template.event_union(events=[])
        largest_addition = (
            self.template.maximum_number_of_parts - stated.total()
            if self.is_open
            else min(0, self.template.maximum_number_of_parts - stated.total())
        )
        sequences = [
            [*stated.elements(), *added]
            for number_added in range(largest_addition + 1)
            if limits.allows_number_of_parts(
                number_of_parts=stated.total() + number_added
            )
            for added in itertools.combinations_with_replacement(
                self.template.relation.part_classes, number_added
            )
        ]
        return (
            PartClassSequences(template=self.template, sequences=sequences)
            .without_impossible_sequences(class_circuit=self.class_circuit)
            .event
        )


# %% the alternatives of a query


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

    stated_parts: dict[str, StatedParts]
    """
    The parts the alternative states for every relation, keyed by its name.
    """

    condition: StructureConditionTranslator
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

    def structure_event(self, *, limits: OpenStructureLimits) -> Event:
        """
        :param limits: How many parts a relation left open may have.
        :return: The event over the positions of every relation that holds for exactly
            the structures the stated parts allow.
        """
        events = [stated.event(limits=limits) for stated in self.stated_parts.values()]
        variables = [variable for event in events for variable in event.variables]
        return functools.reduce(
            operator.and_,
            (
                event.fill_missing_variables_pure(variables=variables)
                for event in events
            ),
        )

    def condition_event(self, *, variables: Sequence[Variable]) -> Event:
        """
        :param variables: The variables of the class circuit.
        :return: The event over the variables that holds where the conditions can hold;
            a condition on a position past the last one holds only for an empty part.
        """
        unconstrained = SimpleEvent.universal(variables=variables).as_composite_set()
        if self.condition.conditions_root is None:
            return unconstrained
        kept = [
            self.simple_set_on_circuit(simple_set=simple_set, variables=variables)
            for simple_set in self.condition.event.simple_sets
        ]
        return functools.reduce(
            operator.or_,
            (
                event.fill_missing_variables_pure(variables=variables)
                for event in kept
                if event is not None
            ),
            unconstrained.complement(),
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
            if variable in self.condition.positions and variable not in variables
        ):
            return None
        result = SimpleEvent.from_data(
            {
                variable: simple_set[variable]
                for variable in simple_set.variables
                if variable in variables
            }
        )
        for variable in simple_set.variables:
            position = self.condition.parameter_positions.get(variable)
            if position is None or simple_set[variable].complement().is_empty():
                continue
            template = self.stated_parts[position.relation_name].template
            if position.minimum_number_of_parts > template.maximum_number_of_parts:
                return None
            part = template.position_variables[position.minimum_number_of_parts - 1]
            present = part.make_value(value=list(template.relation.part_classes))
            result[part] = (
                result[part] & present if part in result.variables else present
            )
        return result.as_composite_set()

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
    def has_part_choosing_among_values(self) -> bool:
        """
        Whether a part of the alternative leaves a field to be chosen among given
        values, such as the objects of a world.
        """
        return self.query._ranges_over_values_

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
            variable not in variables for variable in self.condition.parameter_positions
        )

    def structure(self, *, values: Mapping[Variable, Any]) -> WeighedStructure | None:
        """
        :param values: The class at every position of every relation, keyed by its
            variable.
        :return: The structure with its query and the condition on its parameters;
            ``None`` if it is not one of this alternative.
        """
        part_classes = {
            name: stated.part_classes_of_values(values=values)
            for name, stated in self.stated_parts.items()
        }
        parts = {
            name: stated.structure_parts(part_classes=part_classes[name])
            for name, stated in self.stated_parts.items()
        }
        if any(
            relation_parts is None for relation_parts in parts.values()
        ) or not self.condition.admits(part_classes=part_classes):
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
                positioned_collections={
                    name: stated.positioned_collection_type
                    for name, stated in self.stated_parts.items()
                    if stated.positioned_collection_type is not None
                },
            )
        )
        return WeighedStructure(
            query=query,
            part_classes=part_classes,
            parameter_condition=self.condition.parameter_condition(
                part_classes=part_classes
            ),
        )


# %% distributions over structures


@dataclass(kw_only=True)
class DrawableStructures(ABC):
    """
    The structures a query allows, to be drawn by their probabilities.
    """

    @abstractmethod
    def sample_structures(self, *, number_of_samples: int) -> list[DrawnStructure]:
        """
        :param number_of_samples: How many structures to draw.
        :return: Every structure drawn at least once, with how often.
        """

    @abstractmethod
    def most_probable_structures(
        self, *, limits: OpenStructureLimits | None = None
    ) -> list[WeighedStructure]:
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
class StructureDistribution(DrawableStructures):
    """
    The distribution over the structures a query allows, as a circuit over the class of
    the part at every position of every relation, with the alternatives of the query
    that give every structure its query.
    """

    circuit: ProbabilisticModel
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
    ) -> WeighedStructure:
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
            part_classes={
                name: stated.part_classes_of_values(values=values)
                for name, stated in self.alternatives[0].stated_parts.items()
            }
        )

    def sample_structures(self, *, number_of_samples: int) -> list[DrawnStructure]:
        drawn = Counter(
            tuple(sample.tolist())
            for sample in self.circuit.sample(amount=number_of_samples)
        )
        return [
            DrawnStructure.from_weighed_structure(
                structure=self.structure_of_sample(sample=sample),
                number_of_draws=number_of_draws,
            )
            for sample, number_of_draws in drawn.items()
        ]

    def structures_by_probability(self) -> Iterator[WeighedStructure]:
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
    ) -> list[WeighedStructure]:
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
class EnumeratedStructures(DrawableStructures):
    """
    Structures weighed one by one, among them structures that differ only in those of
    their parts.
    """

    structures: list[WeighedStructure]
    """
    The structures, each weighed by the log of its probability.
    """

    def sample_structures(self, *, number_of_samples: int) -> list[DrawnStructure]:
        numbers_of_draws = np.random.multinomial(
            number_of_samples,
            np.exp([structure.log_weight for structure in self.structures]),
        )
        return [
            DrawnStructure.from_weighed_structure(
                structure=structure, number_of_draws=int(number_of_draws)
            )
            for structure, number_of_draws in zip(self.structures, numbers_of_draws)
            if number_of_draws
        ]

    def most_probable_structures(
        self, *, limits: OpenStructureLimits | None = None
    ) -> list[WeighedStructure]:
        structures = sorted(
            self.structures, key=lambda structure: structure.log_weight, reverse=True
        )
        if limits is None:
            return structures
        return structures[
            : limits.most_probable_kept(
                probabilities=np.exp([structure.log_weight for structure in structures])
            )
        ]


# %% the models of the parameters of structures


@dataclass(kw_only=True)
class StructureParameterModels(ABC):
    """
    Gives the model of the parameters of a structure.
    """

    @abstractmethod
    def parameter_model(
        self,
        *,
        relational_circuit: RelationalProbabilisticCircuit,
        parameters: UnderspecifiedParameters,
    ) -> ProbabilisticModel:
        """
        :param relational_circuit: The circuit of the class of the statement.
        :param parameters: The parameters of a statement that states every part of its
            relations, and of the relations of its parts.
        :return: The model of the parameters, neither conditioned on the values the
            statement states nor truncated to its conditions.
        """


@dataclass(kw_only=True)
class ParameterizedCandidate:
    """
    A structure whose likelihood is to be computed, with its parameters.
    """

    candidate: StructureCandidate
    """
    The structure.
    """

    parameters: UnderspecifiedParameters
    """
    The parameters of the structure, with the values and conditions its query states.
    """

    choices: ModelledChoices
    """
    What the structure chooses among the values its fields range over.
    """

    @property
    def states_only_choices(self) -> bool:
        """
        Whether the query states neither a value nor a condition on the parameters, so
        that they do not change the probability of the structure.
        """
        return (
            not self.parameters.conditioning_assignments_from_literal_values
            and self.parameters.truncation_assignments_from_where_conditions is None
        )


@dataclass(kw_only=True)
class CandidateSelection:
    """
    The structures to weigh against each other.
    """

    possible: list[ParameterizedCandidate] = field(default_factory=list)
    """
    The structures whose likelihood is to be computed.
    """

    impossible: list[ParameterizedCandidate] = field(default_factory=list)
    """
    Structures that no object there is to choose from makes possible.
    """

    def most_probable_possible(
        self, *, limits: OpenStructureLimits
    ) -> list[ParameterizedCandidate]:
        """
        :param limits: How many structures there may be.
        :return: The most probable of the :attr:`possible` ones, as many as allowed.
        """
        return sorted(
            self.possible,
            key=lambda possible: possible.candidate.structure.log_weight,
            reverse=True,
        )[: limits.maximum_number_of_structures]


@dataclass(kw_only=True)
class StructureLikelihood:
    """
    How probable a structure makes the values and conditions of its query.
    """

    parameterized_candidate: ParameterizedCandidate
    """
    The structure with its parameters.
    """

    model: ProbabilisticModel
    """
    The model of the parameters.
    """

    @property
    def candidate(self) -> StructureCandidate:
        """
        The structure.
        """
        return self.parameterized_candidate.candidate

    @property
    def parameters(self) -> UnderspecifiedParameters:
        """
        The parameters of the structure.
        """
        return self.parameterized_candidate.parameters

    @cached_property
    def truncation(self) -> LogTruncation[ProbabilisticModel]:
        """
        The model conditioned on the values and truncated to the conditions, with the
        log of their joint density.
        """
        return self.parameters.log_truncated_to_statement(model=self.model)

    @property
    def log_weight(self) -> float:
        """
        The log of the joint density of the structure, the values and the conditions.
        """
        return self.candidate.log_prior + self.truncation.log_probability

    @property
    def log_likelihood_of_domains(self) -> float:
        """
        The log of the likelihood that the structure chooses any of the values its
        fields range over, given the values and the conditions.
        """
        return self.parameters.log_truncated_to_domains(
            model=self.truncation.distribution
        ).log_probability

    @property
    def continuous_values(self) -> set[Variable]:
        """
        The continuous variables whose value is stated, which only have a density.
        """
        return {
            variable
            for variable in self.parameters.conditioning_assignments_from_literal_values
            if isinstance(variable, Continuous)
        }

    def log_weight_without(self, *, ignored_values: Collection[Variable]) -> float:
        """
        :param ignored_values: Variables whose stated value is ignored.
        :return: The :attr:`log_weight` if the query did not state these values.
        """
        return (
            self.candidate.log_prior
            + self.parameters.log_truncated_to_statement(
                model=self.model, ignored_values=ignored_values
            ).log_probability
        )


# %% grounding the structures of a query


@dataclass(kw_only=True)
class StatedPattern:
    """
    A pattern a query states for a part of one of its relations.
    """

    pattern: Match
    """
    The pattern.
    """

    relation_name: str
    """
    The name of the relation.
    """

    index: int
    """
    The position of the pattern among the parts the query states for the relation.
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

    replaced_parts: dict[tuple[str, int], Match] = field(default_factory=dict)
    """
    The patterns of the parts with their structures, keyed by the name of the relation
    and the position of the part in it.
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
                (part.relation_name, part.index): candidate.structure.query,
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


@dataclass(kw_only=True)
class StructureGrounding:
    """
    Gives the distribution over the structures a query allows, given everything it
    states. What it states about parts weighs only the most probable structures.

    .. note:: The density of a continuous value weighs alternatives against each other
        only if all of them state the value.
    """

    relational_circuit: RelationalProbabilisticCircuit
    """
    The fitted relational circuit whose structures are weighed.
    """

    open_structure_limits: OpenStructureLimits = field(
        default_factory=OpenStructureLimits
    )
    """
    How many parts a relation left open may have, and how many structures are weighed
    by the models of their parameters.
    """

    parameter_models: StructureParameterModels | None = None
    """
    The models of the parameters of the structures, needed only by conditions on
    parameters the class circuit does not model; without them, values stated for parts
    do not weigh the structures.
    """

    field_generation: RandomVariableGeneration = field(
        default_factory=RelationGeneration
    )
    """
    What draws the fields and relations a query does not state.
    """

    are_instances_checked: bool = False
    """
    Whether the instances drawn are checked against the query, so that what a condition
    says beyond the model of a structure is left out instead of refused.
    """

    feature_values_of_objects: dict[tuple[int, ...], FeatureValuesOfObjects] = field(
        default_factory=dict
    )
    """
    The features of the objects parts choose among, keyed by the identities of the
    objects, computed once as long as the world they are in is unchanged.
    """

    _exclusions_of_objects: dict[Hashable, bool] = field(
        init=False, repr=False, default_factory=dict
    )
    """
    Whether the class circuit gives none of some objects a density, keyed by the
    features of the objects.
    """

    _groundings_of_parts: dict[tuple[str, type], StructureGrounding] = field(
        init=False, repr=False, default_factory=dict
    )
    """
    The grounding of the parts of every relation and class met so far.
    """

    _structures_of_open_patterns: dict[Hashable, DrawableStructures] = field(
        init=False, repr=False, default_factory=dict
    )
    """
    The structures of patterns that leave every value open, keyed by the fields that are
    generated for them.
    """

    # %% the circuit

    @property
    def templates(self) -> dict[str, CollectionDistributionTemplate]:
        """
        The fitted template of every relation of the circuit, keyed by its name.
        """
        return self.relational_circuit.collection_distribution_templates

    @cached_property
    def class_circuit(self) -> ProbabilisticModel:
        """
        The fitted circuit of the owner class, every variable named as a query of the
        class names it, also where the class is that of a part.
        """
        circuit = self.relational_circuit.class_probabilistic_circuit
        class_name = self.relational_circuit.class_.__name__
        qualified_variables = {
            variable: dataclasses.replace(
                variable,
                name=get_class_and_attribute_name(class_name, variable.name),
            )
            for variable in circuit.variables
            if not variable.name.startswith(f"{class_name}.")
        }
        if not qualified_variables:
            return circuit
        qualified = copy.deepcopy(circuit)
        qualified.update_variables(new_variables=qualified_variables)
        return qualified

    def grounding_of_part(
        self, *, relation_name: str, part_class: type
    ) -> StructureGrounding:
        """
        :param relation_name: The name of a relation of the circuit.
        :param part_class: The class of a part of the relation.
        :return: The grounding of the structures of parts of that class.
        """
        key = relation_name, part_class
        if key not in self._groundings_of_parts:
            self._groundings_of_parts[key] = StructureGrounding(
                relational_circuit=self.templates[relation_name].template_of_part_class(
                    part_class=part_class
                ),
                open_structure_limits=self.open_structure_limits,
                parameter_models=self.parameter_models,
                field_generation=self.field_generation,
                are_instances_checked=self.are_instances_checked,
                feature_values_of_objects=self.feature_values_of_objects,
            )
        return self._groundings_of_parts[key]

    # %% what a query leaves open

    def patterns_of_parts(self, *, query: Match | OR) -> list[StatedPattern]:
        """
        :param query: A query, or alternatives of them.
        :return: The patterns the query states for parts of classes the circuit was
            fitted on; none for alternatives or a query of another class.
        """
        if (
            not isinstance(query, Match)
            or query._type_ is not self.relational_circuit.class_
        ):
            return []
        return [
            StatedPattern(
                pattern=part,
                relation_name=name,
                index=index,
                name=template.relation.part_name(index=index),
                grounding=self.grounding_of_part(
                    relation_name=name, part_class=part._type_
                ),
            )
            for name, template in self.templates.items()
            if template.relation.value_stated_in(query=query) is not ...
            for index, part in enumerate(template.relation.stated_parts_in(query=query))
            if isinstance(part, Match) and part._type_ in template.relation.part_classes
        ]

    def leaves_structure_open(self, *, query: Match | OR) -> bool:
        """
        :param query: A query of the class of the circuit, or alternatives of them.
        :return: Whether the query allows more than the one structure it states; a
            query of another class states no structure of the circuit.
        """
        self.field_generation.state_fields_to_generate(expression=query)
        if isinstance(query, OR):
            return True
        if query._type_ is not self.relational_circuit.class_:
            return False
        return any(
            template.relation.is_left_open_in(query=query)
            for template in self.templates.values()
        )

    def leaves_any_structure_open(self, *, query: Match) -> bool:
        """
        :param query: A query of the class of the circuit.
        :return: Whether the query, a part it states or a part nested in one leaves a
            relation open.
        """
        return self.leaves_structure_open(query=query) or any(
            part.grounding.leaves_any_structure_open(query=part.pattern)
            for part in self.patterns_of_parts(query=query)
        )

    def states_conditions_of_a_part(self, *, query: Match | OR) -> bool:
        """
        :param query: A query of the class of the circuit, or alternatives of them.
        :return: Whether the pattern of a part the query states, or of a part nested in
            one, has conditions of its own.
        """
        return any(
            bool(part.pattern._conditions_beyond_implied_domains_)
            or part.grounding.states_conditions_of_a_part(query=part.pattern)
            for part in self.patterns_of_parts(query=query)
        )

    def states_parts_without_order(self, *, query: Match | OR) -> bool:
        """
        :param query: A query of the class of the circuit, or alternatives of them.
        :return: Whether the query states the parts of a relation without order, such
            as a set, whose parts are drawn by the positions of its structure.
        """
        return (
            isinstance(query, Match)
            and query._type_ is self.relational_circuit.class_
            and any(
                isinstance(query._kwargs_.get(name), Set)
                for name, template in self.templates.items()
                if not template.relation.is_ordered
            )
        )

    # %% drawing structures

    def structures_to_draw(self, *, query: Match | OR) -> DrawableStructures | None:
        """
        :param query: A query, or alternatives of them.
        :return: The structures the query allows; ``None`` if it states its one
            structure in an order it can be drawn in and what it states does not
            constrain the structure of any part jointly with it.
        """
        if (
            self.leaves_structure_open(query=query)
            or self.states_parts_without_order(query=query)
            or self.states_conditions_of_a_part(query=query)
            or (
                isinstance(query, Match)
                and query._conditions_beyond_implied_domains_
                and any(
                    part.grounding.leaves_any_structure_open(query=part.pattern)
                    for part in self.patterns_of_parts(query=query)
                )
            )
        ):
            return self.ground(query=query)
        return None

    def draw_structures_of_parts(self, *, query: Match) -> Match:
        """
        :param query: A query of the class of the circuit that states every part of
            its relations.
        :return: The query, every part that leaves a relation of its own open given a
            structure drawn from the circuit of the part's class, in nested parts too.
        """
        replaced_parts = {}
        for part in self.patterns_of_parts(query=query):
            drawn = part.grounding.pattern_with_drawn_structure(pattern=part.pattern)
            if drawn is not part.pattern:
                replaced_parts[part.relation_name, part.index] = drawn
        return self.replace_parts(query=query, replaced_parts=replaced_parts)

    def draw_statements(
        self, *, query: Match, number_of_draws: int
    ) -> list[DrawnStructure]:
        """
        :param query: A query as :meth:`draw_structures_of_parts` takes it.
        :param number_of_draws: How many times to draw the structures of its parts.
        :return: Every different combination of structures drawn, with how often.
        """
        drawn = {}
        for _ in range(number_of_draws):
            statement = self.draw_structures_of_parts(query=query)
            if statement is query:
                return [DrawnStructure(query=query, number_of_draws=number_of_draws)]
            combination = drawn.setdefault(
                self.stated_structure(query=statement),
                DrawnStructure(query=statement, number_of_draws=0),
            )
            combination.number_of_draws += 1
        return list(drawn.values())

    def stated_structure(self, *, query: Match) -> Hashable:
        """
        :param query: A query of the class of the circuit that states every part of its
            relations.
        :return: The classes of its parts and of the parts nested in them, equal for
            two statements of one query exactly if they state the same structure.
        """
        nested_structures = {
            (part.relation_name, part.index): part.grounding.stated_structure(
                query=part.pattern
            )
            for part in self.patterns_of_parts(query=query)
        }
        return tuple(
            (
                name,
                index,
                CollectionAssociation.concrete_part_class(part=part),
                nested_structures.get((name, index)),
            )
            for name, template in self.templates.items()
            for index, part in enumerate(template.relation.stated_parts_in(query=query))
        )

    def pattern_with_drawn_structure(self, *, pattern: Match) -> Match:
        """
        :param pattern: A pattern of the class of the circuit that stands for a part.
        :return: The pattern, given the structures :meth:`draw_structures_of_parts`
            draws, unresolved where its own relations were open; the
            :meth:`RandomVariableGeneration.value_of_generated_part` of a pattern that
            states nothing.
        """
        if not pattern._kwargs_:
            value = self.field_generation.value_of_generated_part(part=pattern)
            if value is not pattern:
                return value
        if self.leaves_structure_open(query=pattern):
            [drawn] = self.structures_of_pattern(pattern=pattern).sample_structures(
                number_of_samples=1
            )
            pattern = drawn.query._pattern_copy_(replaced_values={})
        return self.draw_structures_of_parts(query=pattern)

    def structures_of_pattern(self, *, pattern: Match) -> DrawableStructures:
        """
        :param pattern: A pattern of the class of the circuit.
        :return: The structures it allows, grounded once for every pattern that
            leaves every value open.
        """
        if not pattern._leaves_every_value_open_:
            return self.ground(query=pattern)
        key = pattern._factory_, frozenset(pattern._kwargs_)
        if key not in self._structures_of_open_patterns:
            self._structures_of_open_patterns[key] = self.ground(
                query=pattern._pattern_copy_(replaced_values={})
            )
        return self._structures_of_open_patterns[key]

    def replace_parts(
        self, *, query: Match, replaced_parts: Mapping[tuple[str, int], Match]
    ) -> Match:
        """
        :param query: A query of the class of the circuit that states every part of its
            relations.
        :param replaced_parts: Patterns that replace parts of the query, keyed by the
            name of the relation and the position of the part in it.
        :return: A copy of the query with the replaced parts; the query itself if there
            are none.
        """
        if not replaced_parts:
            return query
        replaced_values = {}
        for name in {relation_name for relation_name, _ in replaced_parts}:
            relation = self.templates[name].relation
            stated = relation.stated_parts_in(query=query)
            parts = [
                replaced_parts.get((name, index), part)
                for index, part in enumerate(stated)
            ]
            replaced_values[name] = (
                parts[0] if relation.holds_one_part else type(stated)(parts)
            )
        return query._pattern_copy_(
            replaced_values=replaced_values,
            positioned_collections=query._positioned_collections_,
        )

    # %% weighing structures

    def ground(self, *, query: Match | OR) -> DrawableStructures:
        """
        :param query: A query of the class of the circuit, or alternatives of them.
        :return: The distribution over the structures the query allows, the impossible
            ones left out.
        :raises NoPossibleStructureError: If every structure is impossible.
        :raises SameStructureTwiceError: If two alternatives allow the same structure.
        :raises StructureParameterModelsMissingError: If a condition constrains a
            parameter the class circuit does not model and there are no
            :attr:`parameter_models`.
        :raises ConditionOnUnmodeledParameterError: If these do not model it either,
            unless :attr:`are_instances_checked`.
        :raises CausalQueryLeavesStructureOpenError: If the query asks for a cause.
        """
        self.field_generation.state_fields_to_generate(expression=query)
        patterns = self.alternatives(query=query)
        for pattern in patterns:
            if pattern._has_cause_attributes_:
                raise CausalQueryLeavesStructureOpenError(query=pattern)
        alternatives = [
            self.structure_alternative(alternative=pattern) for pattern in patterns
        ]
        constrains_parts = any(
            alternative.needs_parameter_models(variables=self.class_circuit.variables)
            or self.states_conditions_of_a_part(query=alternative.query)
            for alternative in alternatives
        )
        if constrains_parts and self.parameter_models is None:
            raise StructureParameterModelsMissingError(query=query)
        distribution = self.distribution_given_owner(alternatives=alternatives)
        if distribution is None:
            raise NoPossibleStructureError(query=query)
        is_weighed_by_parts = (
            self.parameter_models is not None
            and any(
                alternative.has_part_with_literal
                or alternative.has_part_choosing_among_values
                for alternative in alternatives
            )
            and (len(alternatives) > 1 or alternatives[0].is_open)
        )
        if not constrains_parts and not is_weighed_by_parts:
            return distribution
        structures = self.weighed_by_likelihood(
            selection=self.select_candidates(distribution=distribution)
        )
        if not structures:
            raise NoPossibleStructureError(query=query)
        return EnumeratedStructures(structures=structures)

    def structure_alternative(self, *, alternative: Match) -> StructureAlternative:
        """
        :param alternative: A query of the class of the circuit.
        :return: The alternative with the parts it states for every relation and its
            conditions.
        """
        conditions = alternative._conditions_beyond_implied_domains_
        condition = StructureConditionTranslator(
            conditions_root=and_(*conditions) if conditions else None,
            owner_class=self.relational_circuit.class_,
            templates=self.templates,
        )
        return StructureAlternative(
            query=alternative,
            stated_parts={
                name: StatedParts.from_value(
                    value=template.relation.value_stated_in(query=alternative),
                    template=template,
                    class_circuit=self.class_circuit,
                    field_generation=self.field_generation,
                )
                for name, template in self.templates.items()
            },
            condition=(
                condition.without_inexpressible_conditions()
                if self.are_instances_checked
                else condition
            ),
        )

    def distribution_given_owner(
        self, *, alternatives: list[StructureAlternative]
    ) -> StructureDistribution | None:
        """
        :param alternatives: The alternatives of a query.
        :return: The distribution over their structures given the values they state for
            the owner and their conditions, as far as the class circuit models them;
            ``None`` if every structure is impossible.
        :raises SameStructureTwiceError: If two alternatives allow the same structure,
            as any two alternatives of a class without relations do.
        """
        if not self.templates and len(alternatives) > 1:
            first, second, *_ = alternatives
            raise SameStructureTwiceError(first=first.query, second=second.query)
        structure_events = [
            alternative.structure_event(limits=self.open_structure_limits)
            for alternative in alternatives
        ]
        for (first, first_event), (second, second_event) in itertools.combinations(
            zip(alternatives, structure_events), 2
        ):
            if not (first_event & second_event).is_empty():
                raise SameStructureTwiceError(first=first.query, second=second.query)
        variables = list(self.class_circuit.variables)
        values = [
            self.values_of_owner(alternative=alternative)
            for alternative in alternatives
        ]
        shared_values = set.intersection(
            *(set(values_of_alternative) for values_of_alternative in values)
        )
        circuits, log_weights = [], []
        for alternative, structure_event, point in zip(
            alternatives, structure_events, values
        ):
            event = structure_event.fill_missing_variables_pure(
                variables=variables
            ) & alternative.condition_event(variables=variables)
            truncation = self.class_circuit_given(point=point, event=event)
            if truncation.distribution is None:
                continue
            comparable_point = {
                variable: value
                for variable, value in point.items()
                if variable in shared_values or not isinstance(variable, Continuous)
            }
            circuits.append(
                truncation.distribution.marginal(
                    variables=self.relational_circuit.position_variables
                )
            )
            log_weights.append(
                truncation.log_probability
                if len(comparable_point) == len(point)
                else self.class_circuit_given(
                    point=comparable_point, event=event
                ).log_probability
            )
        if not circuits:
            return None
        return StructureDistribution(
            circuit=(
                circuits[0]
                if len(circuits) == 1
                else type(circuits[0]).mixture_of(
                    components=circuits,
                    log_weights=np.array(log_weights) - logsumexp(log_weights),
                )
            ),
            alternatives=alternatives,
        )

    def values_of_owner(self, *, alternative: StructureAlternative) -> PartialPointType:
        """
        :param alternative: An alternative of a query.
        :return: The literal values it states for variables of the class circuit.
        """
        statement = alternative.query_without_parts
        if not statement._states_a_literal_:
            return {}
        parameters = UnderspecifiedParameters(
            statement=statement, field_generation=self.field_generation
        )
        variable_by_name = {
            variable.name: variable for variable in self.class_circuit.variables
        }
        return {
            variable_by_name[variable.name]: value
            for variable, value in parameters.conditioning_assignments_from_literal_values.items()
            if variable.name in variable_by_name
        }

    def class_circuit_given(
        self, *, point: PartialPointType, event: Event
    ) -> LogTruncation[ProbabilisticModel]:
        """
        :param point: Values of variables of the class circuit.
        :param event: An event over every variable of the class circuit.
        :return: The class circuit conditioned on the values and truncated to the event,
            with the log of their joint density.
        """
        if not point:
            return self.class_circuit.log_truncated(event=event)
        conditioned = self.class_circuit.log_conditional(point=point)
        if conditioned.distribution is None:
            return LogTruncation.impossible()
        truncation = conditioned.distribution.log_truncated(event=event)
        return LogTruncation(
            distribution=truncation.distribution,
            log_probability=conditioned.log_likelihood + truncation.log_probability,
        )

    def log_priors(
        self, *, structures: list[WeighedStructure]
    ) -> npt.NDArray[np.float64]:
        """
        :param structures: Structures of the relations of the circuit.
        :return: The log of the probability the class circuit gives each of them before
            anything a query states.
        """
        [log_priors] = self.class_circuit.log_likelihoods_under_marginals(
            event_groups=[
                EventsOverVariables(
                    variables=[
                        variable
                        for template in self.templates.values()
                        for variable in template.position_variables
                    ],
                    events=np.array(
                        [
                            [
                                value
                                for name, template in self.templates.items()
                                for value in template.position_value_indices(
                                    part_classes=structure.part_classes[name]
                                )
                            ]
                            for structure in structures
                        ]
                    ),
                )
            ]
        )
        return log_priors

    # %% structures with those of their parts

    def structure_candidates(
        self,
        *,
        distribution: StructureDistribution,
        constrained_names: Collection[str] = (),
    ) -> list[StructureCandidate]:
        """
        :param distribution: The distribution over structures of the circuit.
        :param constrained_names: The names of the variables that conditions on an
            object the instance is a part of constrain.
        :return: The most probable structures, each with every structure of the parts
            that the query constrains, without the conditions of the parts.
        """
        structures = distribution.most_probable_structures(
            limits=self.open_structure_limits
        )
        return self.most_probable_candidates(
            candidates=[
                candidate
                for structure, log_prior in zip(
                    structures, self.log_priors(structures=structures)
                )
                for candidate in self.candidates_with_parts(
                    candidate=StructureCandidate(
                        structure=structure, log_prior=float(log_prior)
                    ),
                    constrained_names=constrained_names,
                )
            ]
        )

    def select_candidates(
        self, *, distribution: StructureDistribution
    ) -> CandidateSelection:
        """
        :param distribution: The distribution over structures of the circuit.
        :return: The most probable structures, as :meth:`structure_candidates` gives
            them, but with those a part of which no object fits set apart, which do not
            count towards the limits.
        """
        selection = CandidateSelection()
        progress = StructureSelectionProgress(limits=self.open_structure_limits)
        structures = distribution.structures_by_probability()
        while not progress.is_complete and (
            batch := list(
                itertools.islice(
                    structures, self.open_structure_limits.maximum_number_of_structures
                )
            )
        ):
            for structure, log_prior in zip(batch, self.log_priors(structures=batch)):
                if progress.is_complete:
                    return selection
                candidates = [
                    self.parameterized(candidate=candidate)
                    for candidate in self.candidates_with_parts(
                        candidate=StructureCandidate(
                            structure=structure, log_prior=float(log_prior)
                        ),
                        constrained_names=(),
                    )
                ]
                number_of_possible = len(selection.possible)
                for candidate in candidates:
                    if self.is_ruled_out_by_objects(candidate=candidate):
                        selection.impossible.append(candidate)
                    else:
                        selection.possible.append(candidate)
                progress.count_structure(
                    probability=float(np.exp(structure.log_weight)),
                    is_possible=len(selection.possible) > number_of_possible,
                )
        return selection

    def candidates_of_pattern(
        self, *, pattern: Match, constrained_names: Collection[str]
    ) -> list[StructureCandidate]:
        """
        :param pattern: A pattern of the class of the circuit that stands for a part.
        :param constrained_names: As :meth:`structure_candidates` takes them.
        :return: The :meth:`structure_candidates` of the pattern; none if it allows no
            structure.
        """
        self.field_generation.state_fields_to_generate(expression=pattern)
        alternative = self.structure_alternative(alternative=pattern)
        if not self.templates:
            if not alternative.condition.admits(part_classes={}):
                return []
            return [
                StructureCandidate(
                    structure=WeighedStructure(
                        query=pattern._pattern_copy_(
                            replaced_values={},
                            satisfied_conditions=pattern._conditions_beyond_implied_domains_,
                        ),
                        part_classes={},
                        parameter_condition=alternative.condition.parameter_condition(
                            part_classes={}
                        ),
                    ),
                    log_prior=0.0,
                )
            ]
        distribution = self.distribution_given_owner(alternatives=[alternative])
        if distribution is None:
            return []
        return self.structure_candidates(
            distribution=distribution, constrained_names=constrained_names
        )

    def candidates_with_parts(
        self, *, candidate: StructureCandidate, constrained_names: Collection[str]
    ) -> list[StructureCandidate]:
        """
        :param candidate: A structure of the relations of the circuit.
        :param constrained_names: As :meth:`structure_candidates` takes them.
        :return: The structure with every combination of the structures of the parts
            the query constrains; none where a condition needs a part it lacks.
        """
        query = candidate.structure.query
        condition = candidate.structure.parameter_condition
        names = {
            *constrained_names,
            *(variable.name for variable in (condition.variables if condition else ())),
        }
        combinations = [
            PartStructureCombination(
                log_weight=candidate.structure.log_weight, log_prior=candidate.log_prior
            )
        ]
        for part in self.patterns_of_parts(query=query):
            if not part.is_constrained_by(names=names):
                continue
            candidates_of_part = part.grounding.candidates_of_pattern(
                pattern=part.pattern,
                constrained_names=part.names_within(names=names),
            )
            combinations = self.most_probable_combinations(
                combinations=[
                    combination.combine_with_part(
                        part=part, candidate=candidate_of_part
                    )
                    for combination in combinations
                    for candidate_of_part in candidates_of_part
                ]
            )
        result = []
        for combination in combinations:
            query_with_parts = self.replace_parts(
                query=query, replaced_parts=combination.replaced_parts
            )
            conditions = list(combination.conditions)
            if condition is not None:
                conditions.append(
                    self.condition_on_present_parts(
                        condition=condition, query=query_with_parts
                    )
                )
            if any(part_condition.is_empty() for part_condition in conditions):
                continue
            result.append(
                StructureCandidate(
                    structure=dataclasses.replace(
                        candidate.structure,
                        query=query_with_parts,
                        parameter_condition=self.intersection(events=conditions),
                        log_weight=combination.log_weight,
                    ),
                    log_prior=combination.log_prior,
                )
            )
        return result

    @staticmethod
    def intersection(*, events: list[Event]) -> Event | None:
        """
        :param events: Events, each over some variables.
        :return: Their intersection over all of the variables; ``None`` without events.
        """
        if not events:
            return None
        variables = {variable for event in events for variable in event.variables}
        return functools.reduce(
            operator.and_,
            (
                event.fill_missing_variables_pure(variables=variables)
                for event in events
            ),
        )

    def most_probable_combinations(
        self, *, combinations: list[PartStructureCombination]
    ) -> list[PartStructureCombination]:
        """
        :param combinations: Combinations of structures of parts.
        :return: The most probable ones, as many as there may be structures.
        """
        return sorted(
            combinations, key=lambda combination: combination.log_weight, reverse=True
        )[: self.open_structure_limits.maximum_number_of_structures]

    def most_probable_candidates(
        self, *, candidates: list[StructureCandidate]
    ) -> list[StructureCandidate]:
        """
        :param candidates: Structures.
        :return: The most probable ones, as many as there may be structures.
        """
        return sorted(
            candidates,
            key=lambda candidate: candidate.structure.log_weight,
            reverse=True,
        )[: self.open_structure_limits.maximum_number_of_structures]

    # %% conditions on parts of parts

    def condition_on_present_parts(self, *, condition: Event, query: Match) -> Event:
        """
        :param condition: A condition on the parameters of a structure.
        :param query: The query that states the structure, and those of the parts the
            condition constrains.
        :return: The condition, every part counted from the start; it does not hold
            where it constrains a parameter of a part that is not there.
        """
        names = {
            variable: self.parameter_name_in(name=variable.name, query=query)
            for variable in condition.variables
        }
        if all(variable.name == name for variable, name in names.items()):
            return condition
        kept = []
        for simple_set in condition.simple_sets:
            if any(
                names[variable] is None
                and not simple_set[variable].complement().is_empty()
                for variable in simple_set.variables
            ):
                continue
            admitted_values = {}
            for variable in simple_set.variables:
                if names[variable] is None:
                    continue
                parameter = dataclasses.replace(variable, name=names[variable])
                admitted_values[parameter] = simple_set[variable] & admitted_values.get(
                    parameter, simple_set[variable]
                )
            kept.append(SimpleEvent.from_data(admitted_values))
        return Event.from_simple_sets(*kept).make_disjoint()

    def parameter_name_in(self, *, name: str, query: Match) -> str | None:
        """
        :param name: The name of a parameter of an instance or of a part in it, which
            may count parts from the end.
        :param query: The query that states the structure of the instance.
        :return: The name, every part counted from the start; ``None`` if the instance
            lacks the part or the class of the part does not declare the parameter.
        """
        for relation_name, template in self.templates.items():
            relation = template.relation
            if not name.startswith(
                (
                    f"{relation.qualified_field_name}[",
                    f"{relation.qualified_field_name}.",
                )
            ):
                continue
            parts = list(relation.stated_parts_in(query=query))
            for index in range(-len(parts), len(parts)):
                prefix = f"{relation.part_name(index=index)}."
                if not name.startswith(prefix):
                    continue
                part, name_in_part = parts[index], name.removeprefix(prefix)
                name_from_the_start = relation.part_name(index=index % len(parts))
                part_class = CollectionAssociation.concrete_part_class(part=part)
                if (
                    "[" not in name_in_part
                    and StructureConditionTranslator.declared_type(
                        circuit=template.template_of_part_class(part_class=part_class),
                        attribute_names=name_in_part.split("."),
                    )
                    is None
                ):
                    return None
                if not isinstance(part, Match):
                    return f"{name_from_the_start}.{name_in_part}"
                nested_name = self.grounding_of_part(
                    relation_name=relation_name, part_class=part_class
                ).parameter_name_in(
                    name=f"{part_class.__name__}.{name_in_part}", query=part
                )
                return (
                    None
                    if nested_name is None
                    else name_from_the_start
                    + nested_name.removeprefix(part_class.__name__)
                )
            return None
        return name

    # %% what the objects rule out

    def groundings_by_part_name(self, *, query: Match) -> dict[str, StructureGrounding]:
        """
        :param query: A query of the class of the circuit that states every part of its
            relations.
        :return: This grounding and that of every part the query states and of the parts
            nested in them, keyed by what the names of their variables begin with.
        """
        class_name = self.relational_circuit.class_.__name__
        groundings = {class_name: self}
        for part in self.patterns_of_parts(query=query):
            groundings.update(
                {
                    part.name + name.removeprefix(part.class_name): grounding
                    for name, grounding in part.grounding.groundings_by_part_name(
                        query=part.pattern
                    ).items()
                }
            )
        return groundings

    @cached_property
    def _variables_of_class_circuit(self) -> SortedSet[Variable]:
        """
        The variables of the class circuit.
        """
        return self.class_circuit.variables

    def modelled_variables(
        self, *, name: str, parameters: UnderspecifiedParameters
    ) -> dict[Variable, Variable]:
        """
        :param name: What the names of the variables of an instance of the class of the
            circuit begin with in the parameters.
        :param parameters: The parameters of a structure that holds the instance.
        :return: The variable of the class circuit for every variable of the instance
            it models.
        """
        class_name = self.relational_circuit.class_.__name__
        return {
            parameters.variables[qualified_name]: variable
            for variable in self._variables_of_class_circuit
            if (qualified_name := name + variable.name.removeprefix(class_name))
            in parameters.variables
        }

    def parameterized(self, *, candidate: StructureCandidate) -> ParameterizedCandidate:
        """
        :param candidate: A structure of the relations of the circuit.
        :return: The structure with its parameters, a part that nothing constrains given
            a drawn structure, which the likelihood does not depend on.
        """
        statement = self.draw_structures_of_parts(query=candidate.structure.query)
        parameters = UnderspecifiedParameters(
            statement=statement,
            field_generation=self.field_generation,
            parameter_condition=candidate.structure.parameter_condition,
            feature_values_of_objects=self.feature_values_of_objects,
        )
        return ParameterizedCandidate(
            candidate=candidate,
            parameters=parameters,
            choices=parameters.modelled_choices(
                modelled_variables={
                    variable
                    for name, grounding in self.groundings_by_part_name(
                        query=statement
                    ).items()
                    for variable in grounding.modelled_variables(
                        name=name, parameters=parameters
                    )
                }
            ),
        )

    def is_ruled_out_by_objects(self, *, candidate: ParameterizedCandidate) -> bool:
        """
        :param candidate: A structure of the relations of the circuit.
        :return: Whether a part of it chooses among objects that parts of its class
            never have in any structure; never for a structure whose probability the
            query changes by more than its choices.
        """
        if not candidate.states_only_choices:
            return False
        parameters = candidate.parameters
        return any(
            grounding.excludes_objects(
                domain=domain,
                modelled_variables=grounding.modelled_variables(
                    name=name, parameters=parameters
                ),
            )
            for name, grounding in self.groundings_by_part_name(
                query=parameters.statement
            ).items()
            for domain in parameters.domains_of_objects
        )

    def excludes_objects(
        self,
        *,
        domain: DomainObjectPoints,
        modelled_variables: dict[Variable, Variable],
    ) -> bool:
        """
        :param domain: Objects.
        :param modelled_variables: The variable of the class circuit for variables of
            the features of the objects.
        :return: Whether the class circuit gives none of the objects a density.
        """
        features = domain.features_to_score(modelled_variables=modelled_variables)
        if features is None:
            return False
        variables = [modelled_variables[variable] for variable in features.variables]
        key = (
            tuple(variable.name for variable in variables),
            features.events.tobytes(),
        )
        if key not in self._exclusions_of_objects:
            [log_likelihoods] = self.class_circuit.marginal_log_likelihoods(
                event_groups=[
                    EventsOverVariables(variables=variables, events=features.events)
                ]
            )
            self._exclusions_of_objects[key] = bool(np.all(log_likelihoods == -np.inf))
        return self._exclusions_of_objects[key]

    # %% likelihoods

    def weighed_by_likelihood(
        self, *, selection: CandidateSelection
    ) -> list[WeighedStructure]:
        """
        :param selection: Structures of the relations of the circuit.
        :return: Those that can have the values, satisfy the conditions of their queries
            and choose among the objects these offer, each weighed by the log of its
            probability given them.
        """
        likelihoods_of_alternatives: dict[int, list[StructureLikelihood]] = {}
        for candidate in selection.most_probable_possible(
            limits=self.open_structure_limits
        ):
            likelihoods_of_alternatives.setdefault(
                candidate.candidate.structure.alternative_index, []
            ).append(self.structure_likelihood(candidate=candidate))
        if not likelihoods_of_alternatives:
            return []
        values_of_alternatives = {
            index: set.union(*(item.continuous_values for item in likelihoods))
            for index, likelihoods in likelihoods_of_alternatives.items()
        }
        shared_values = set.intersection(*values_of_alternatives.values())
        possible: list[StructureLikelihood] = []
        weighed_choices: list[WeighedChoices] = []
        for index, likelihoods in likelihoods_of_alternatives.items():
            log_weight = logsumexp([item.log_weight for item in likelihoods])
            if log_weight == -np.inf:
                continue
            ignored_values = values_of_alternatives[index] - shared_values
            comparable_log_weight = (
                logsumexp(
                    [
                        item.log_weight_without(ignored_values=ignored_values)
                        for item in likelihoods
                    ]
                )
                if ignored_values
                else log_weight
            )
            for item in likelihoods:
                if item.log_weight == -np.inf:
                    continue
                possible.append(item)
                weighed_choices.append(
                    WeighedChoices(
                        choices=item.parameterized_candidate.choices,
                        log_prior=item.log_weight - log_weight + comparable_log_weight,
                        log_likelihood=item.log_likelihood_of_domains,
                    )
                )
        weighed_choices.extend(
            WeighedChoices(
                choices=candidate.choices,
                log_prior=candidate.candidate.log_prior,
                log_likelihood=-np.inf,
            )
            for candidate in selection.impossible
        )
        log_weights = ChoiceWeights(structures=weighed_choices).log_weights
        if np.all(log_weights == -np.inf):
            return []
        return [
            dataclasses.replace(item.candidate.structure, log_weight=float(log_weight))
            for item, log_weight in zip(possible, log_weights - logsumexp(log_weights))
            if log_weight > -np.inf
        ]

    def structure_likelihood(
        self, *, candidate: ParameterizedCandidate
    ) -> StructureLikelihood:
        """
        :param candidate: A structure of the relations of the circuit.
        :return: The likelihood of what its query states.
        :raises ConditionOnUnmodeledParameterError: If a condition constrains a
            parameter the model of the structure lacks, unless
            :attr:`are_instances_checked`.
        """
        structure = candidate.candidate.structure
        condition = structure.parameter_condition
        model = self.parameter_models.parameter_model(
            relational_circuit=self.relational_circuit, parameters=candidate.parameters
        )
        unmodeled = self.constrained_variables(condition=condition).difference(
            model.variables
        )
        if unmodeled and self.are_instances_checked:
            modeled = set(condition.variables).intersection(model.variables)
            return self.structure_likelihood(
                candidate=self.parameterized(
                    candidate=dataclasses.replace(
                        candidate.candidate,
                        structure=dataclasses.replace(
                            structure,
                            parameter_condition=(
                                condition.marginal(variables=modeled)
                                if modeled
                                else None
                            ),
                        ),
                    )
                )
            )
        if unmodeled:
            raise ConditionOnUnmodeledParameterError(
                query=structure.query,
                parameter_names=sorted(variable.name for variable in unmodeled),
            )
        return StructureLikelihood(parameterized_candidate=candidate, model=model)

    @staticmethod
    def constrained_variables(*, condition: Event | None) -> set[Variable]:
        """
        :param condition: A condition on parameters; ``None`` for no condition.
        :return: The variables the condition does not leave on their full domain.
        """
        if condition is None:
            return set()
        return {
            variable
            for simple_set in condition.simple_sets
            for variable in simple_set.variables
            if not simple_set[variable].complement().is_empty()
        }

    @staticmethod
    def alternatives(*, query: Match | OR) -> list[Match]:
        """
        :param query: A query, or alternatives of them.
        :return: The patterns of the alternatives.
        :raises AlternativeIsNotAPatternError: If an alternative is not a pattern.
        """
        if isinstance(query, Match):
            return [query]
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
        return patterns
