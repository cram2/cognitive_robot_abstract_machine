"""
The distribution over the structures a query of a relational circuit allows: which parts
of which concrete classes each relation holds, and in which order.
"""

from __future__ import annotations

import copy
import functools
import itertools
import operator
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp
from sortedcontainers import SortedSet
from typing_extensions import TYPE_CHECKING, Any

from krrood.entity_query_language.factories import and_
from krrood.entity_query_language.operators.core_logical_operators import (
    OR,
    flatten_operands,
)
from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.query.stated_values import (
    PositionedElements,
    PositionedFrozenElements,
    SequencePattern,
)
from krrood.entity_query_language.query.query import MatchedEntity
from krrood.entity_query_language.query.unstated_field_generation import (
    UnstatedFieldGeneration,
)
from krrood.parametrization.random_variable_generation import RelationGeneration
from krrood.parametrization.feature_extraction.collection_association import (
    CollectionAssociation,
    EmptyPosition,
)
from krrood.probabilistic_models.distributions.distributions import SymbolicDistribution
from krrood.probabilistic_models.probabilistic_circuit.relational.exceptions import (
    AlternativeIsNotAPatternError,
    NoPossibleStructureError,
    SameStructureTwiceError,
    StructureOfNoAlternativeError,
    StructureParameterModelsMissingError,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.open_structure_limits import (
    OpenStructureLimits,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structure_conditions import (
    StructureConditionTranslator,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    SparseEntries,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.inner_layer_edge import (
    InnerLayerEdges,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.discrete_layer import (
    SymbolicLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from krrood.random_events.product_algebra import Event, SimpleEvent
from krrood.random_events.variable import Symbolic, Variable

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_model import ProbabilisticModel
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

    field_generation: UnstatedFieldGeneration
    """
    What gives the value of a part no query states, from the pattern of its class.
    """

    @classmethod
    def from_value(
        cls,
        *,
        value: Any,
        template: CollectionDistributionTemplate,
        field_generation: UnstatedFieldGeneration,
    ) -> StatedParts:
        """
        :param value: What a query assigns a relation: its parts, the one part of a
            relation of one part, or ``...``.
        :param template: The fitted template of the relation.
        :param field_generation: What gives the value of a part no query states.
        :return: The parts the value states.
        """
        if value is ...:
            parts = [...]
        elif template.relation.holds_one_part:
            parts = [] if value is None else [value]
        else:
            parts = list(value)
        if template.relation.is_ordered:
            return StatedSequence(
                parts=parts, template=template, field_generation=field_generation
            )
        return StatedCollection(
            parts=parts, template=template, field_generation=field_generation
        )

    @property
    def is_open(self) -> bool:
        """
        Whether the relation may have parts besides the stated ones.
        """
        return any(part is ... for part in self.parts)

    @abstractmethod
    def structure_parts(
        self, *, part_classes: Sequence[type]
    ) -> Collection[Any] | None:
        """
        :param part_classes: The classes of the parts of a structure of the relation,
            in order.
        :return: The parts of that structure, in the collection type of the relation:
            every stated part, and a pattern of its class for every other part;
            ``None`` if the stated parts do not allow the structure.
        """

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
        The first ``...`` takes as few parts as it can.
        """
        return self.aligned_parts(parts=self.parts, part_classes=list(part_classes))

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

    def structure_parts(
        self, *, part_classes: Sequence[type]
    ) -> PositionedElements | None:
        """
        The parts come in the order the structure draws them in, every stated pattern
        copied, since the query matched it as an element of a set.
        """
        stated = [
            part._pattern_copy_(replaced_values={}) if isinstance(part, Match) else part
            for part in self.parts
            if part is not ...
        ]
        remaining = list(part_classes)
        for part in stated:
            part_class = CollectionAssociation.concrete_part_class(part=part)
            if part_class not in remaining:
                return None
            remaining.remove(part_class)
        if remaining and not self.is_open:
            return None
        positioned_elements = (
            PositionedFrozenElements
            if self.template.relation.wrapped_field.container_type is frozenset
            else PositionedElements
        )
        return positioned_elements(
            [
                *stated,
                *(self.drawn_part(part_class=part_class) for part_class in remaining),
            ]
        )

    def event(self, *, limits: OpenStructureLimits) -> Event:
        """
        The parts of an unordered relation take its positions in the order of its part
        classes, so every number of parts of every class is one sequence.
        """
        stated = Counter(
            CollectionAssociation.concrete_part_class(part=part)
            for part in self.parts
            if part is not ...
        )
        part_classes = self.template.relation.part_classes
        if any(part_class not in part_classes for part_class in stated):
            return self.template.event_union(events=[])
        largest = self.template.maximum_number_of_parts
        counts_of_classes = (
            itertools.product(
                *(range(stated[part_class], largest + 1) for part_class in part_classes)
            )
            if self.is_open
            else [tuple(stated[part_class] for part_class in part_classes)]
        )
        return self.template.event_union(
            events=[
                self.template.sequence_event(
                    classes_at_positions=[
                        [part_class]
                        for part_class, count in zip(part_classes, counts)
                        for _ in range(count)
                    ]
                )
                for counts in counts_of_classes
                if sum(counts) <= largest
                and limits.allows_number_of_parts(number_of_parts=sum(counts))
            ]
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

    def condition_event(
        self, *, variables: Sequence[Variable], with_parameters: bool
    ) -> Event:
        """
        :param variables: The variables of the class circuit.
        :param with_parameters: Whether the conditions on the parameters among the
            variables are kept, not only those on the classes at positions.
        :return: The event over the variables that holds where the conditions can hold;
            a condition on a position past the last one holds only for an empty part.
        """
        unconstrained = SimpleEvent.from_data(
            {variable: variable.domain for variable in variables}
        ).as_composite_set()
        if self.condition.conditions_root is None:
            return unconstrained
        kept = [
            self.simple_set_on_circuit(
                simple_set=simple_set,
                variables=variables,
                with_parameters=with_parameters,
            )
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
        self,
        *,
        simple_set: SimpleEvent,
        variables: Sequence[Variable],
        with_parameters: bool,
    ) -> Event | None:
        """
        :param simple_set: A simple set of the event of the conditions.
        :param variables: The variables of the class circuit.
        :param with_parameters: Whether the constraints on parameters among the
            variables are kept.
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
                and (with_parameters or variable in self.condition.positions)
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
            )
        )
        return WeighedStructure(
            query=query,
            part_classes=part_classes,
            parameter_condition=self.condition.parameter_condition(
                part_classes=part_classes
            ),
        )


# %% the distribution over structures


@dataclass(kw_only=True)
class StructureDistribution:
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

    def weighed_structure(
        self, *, values: Mapping[Variable, Any], log_weight: float = 0.0
    ) -> WeighedStructure:
        """
        :param values: The class at every position of every relation, keyed by its
            variable.
        :param log_weight: The log of the probability of the structure.
        :return: The structure, built by the alternative it is one of.
        :raises StructureOfNoAlternativeError: If it is one of no alternative.
        """
        for alternative in self.alternatives:
            structure = alternative.structure(values=values)
            if structure is not None:
                structure.log_weight = log_weight
                return structure
        raise StructureOfNoAlternativeError(
            part_classes={
                name: stated.part_classes_of_values(values=values)
                for name, stated in self.alternatives[0].stated_parts.items()
            }
        )

    def sample_structures(self, *, number_of_samples: int) -> list[DrawnStructure]:
        """
        :param number_of_samples: How many structures to draw from :attr:`circuit`.
        :return: Every structure drawn at least once, with how often.
        """
        drawn = Counter(
            tuple(int(value) for value in sample)
            for sample in self.circuit.sample(amount=number_of_samples)
        )
        result = []
        for sample, number_of_draws in drawn.items():
            structure = self.weighed_structure(
                values={
                    variable: variable.domain.all_elements[value]
                    for variable, value in zip(self.variables, sample)
                }
            )
            result.append(
                DrawnStructure(
                    query=structure.query,
                    number_of_draws=number_of_draws,
                    parameter_condition=structure.parameter_condition,
                )
            )
        return result

    def most_probable_structures(
        self, *, limits: OpenStructureLimits | None = None
    ) -> list[WeighedStructure]:
        """
        :param limits: How many of the structures to give; all of them if ``None``.
        :return: The structures :attr:`circuit` gives a probability, most probable
            first, each weighed by the log of its probability.
        """
        structures = list(
            dict.fromkeys(
                values
                for simple_set in self.circuit.support.simple_sets
                for values in itertools.product(
                    *(
                        [
                            element.element
                            for element in simple_set[variable].simple_sets
                        ]
                        for variable in self.variables
                    )
                )
            )
        )
        with np.errstate(divide="ignore"):
            log_probabilities = np.log(
                [
                    self.circuit.probability(
                        event=SimpleEvent.from_data(
                            {
                                variable: variable.make_value(value=[value])
                                for variable, value in zip(self.variables, values)
                            }
                        ).as_composite_set()
                    )
                    for values in structures
                ]
            )
        order = np.argsort(-log_probabilities, kind="stable")
        kept = (
            len(order)
            if limits is None
            else limits.most_probable_kept(
                probabilities=np.exp(log_probabilities[order])
            )
        )
        return [
            self.weighed_structure(
                values=dict(zip(self.variables, structures[index])),
                log_weight=float(log_probabilities[index]),
            )
            for index in order[:kept]
        ]

    def most_probable_structure(self) -> Match:
        """
        :return: The query of the structure of the highest probability.
        """
        return self.most_probable_structures(
            limits=OpenStructureLimits(maximum_number_of_structures=1)
        )[0].query


# %% the models of the parameters of structures


@dataclass(kw_only=True)
class StructureParameterModels(ABC):
    """
    Gives the model of the parameters of a structure.
    """

    @abstractmethod
    def parameter_model(self, *, structure_query: Match) -> ProbabilisticModel:
        """
        :param structure_query: A query with the parts of every relation stated.
        :return: The model of the parameters the query leaves open, its variables named
            as :class:`~krrood.parametrization.random_events_translator.WhereExpressionToRandomEventTranslator`
            names them.
        """


# %% grounding the structures of a query


@dataclass(kw_only=True)
class StructureGrounding:
    """
    Gives the distribution over the structures a query allows: the class circuit,
    truncated to them and to the query's conditions. A condition on a parameter the
    class circuit does not model, such as one of a part, instead weighs the most
    probable structures by the probability :attr:`parameter_models` give it.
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
    parameters the class circuit does not model.
    """

    field_generation: UnstatedFieldGeneration = field(
        default_factory=RelationGeneration
    )
    """
    What draws the fields and relations a query does not state.
    """

    @property
    def templates(self) -> dict[str, CollectionDistributionTemplate]:
        """
        The fitted template of every relation of the circuit, keyed by its name.
        """
        return self.relational_circuit.collection_distribution_templates

    @property
    def class_circuit(self) -> ProbabilisticModel:
        """
        The fitted circuit of the owner class.
        """
        return self.relational_circuit.class_probabilistic_circuit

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
            name in query._kwargs_
            and StatedParts.from_value(
                value=query._kwargs_[name],
                template=template,
                field_generation=self.field_generation,
            ).is_open
            for name, template in self.templates.items()
        )

    def draw_structures_of_parts(self, *, query: Match) -> Match:
        """
        :param query: A query of the class of the circuit that states every part of
            its relations.
        :return: The query, every part that leaves a relation of its own open given a
            structure drawn from the circuit of the part's class, in nested parts too.
        """
        replaced_values = {}
        for name, template in self.templates.items():
            stated = query._kwargs_.get(name)
            if template.relation.holds_one_part and isinstance(stated, Match):
                drawn = self.part_with_drawn_structure(part=stated, template=template)
                if drawn is not stated:
                    replaced_values[name] = drawn
                continue
            if not isinstance(stated, (list, tuple)):
                continue
            drawn_parts = [
                self.part_with_drawn_structure(part=part, template=template)
                for part in stated
            ]
            if any(
                drawn is not part
                for drawn, part in zip(drawn_parts, stated, strict=True)
            ):
                replaced_values[name] = type(stated)(drawn_parts)
        if not replaced_values:
            return query
        return query._pattern_copy_(replaced_values=replaced_values)

    def part_with_drawn_structure(
        self, *, part: Any, template: CollectionDistributionTemplate
    ) -> Any:
        """
        :param part: A part a query states for a relation of the circuit.
        :param template: The fitted template of the relation.
        :return: The part, given the structures :meth:`draw_structures_of_parts`
            draws if it is a pattern; the
            :meth:`~UnstatedFieldGeneration.value_of_generated_part` of a pattern that states
            nothing.
        """
        if not isinstance(part, Match):
            return part
        if not part._kwargs_:
            value = self.field_generation.value_of_generated_part(part=part)
            if value is not part:
                return value
        part_grounding = self.grounding_of_part(part=part, template=template)
        if part_grounding.leaves_structure_open(query=part):
            [drawn] = part_grounding.ground(query=part).sample_structures(
                number_of_samples=1
            )
            part = drawn.query
        return part_grounding.draw_structures_of_parts(query=part)

    def grounding_of_part(
        self, *, part: Match, template: CollectionDistributionTemplate
    ) -> StructureGrounding:
        """
        :param part: A pattern a query states for a part of a relation of the circuit.
        :param template: The fitted template of the relation.
        :return: The grounding of the structures of the part itself.
        """
        return StructureGrounding(
            relational_circuit=template.template_of_part_class(part_class=part._type_),
            open_structure_limits=self.open_structure_limits,
            field_generation=self.field_generation,
        )

    def leaves_structure_of_a_part_open(self, *, query: Match | OR) -> bool:
        """
        :param query: A query of the class of the circuit, or alternatives of them.
        :return: Whether a part the query states, or a part nested in one, leaves a
            relation of its own open.
        """
        if (
            not isinstance(query, Match)
            or query._type_ is not self.relational_circuit.class_
        ):
            return False
        for name, template in self.templates.items():
            if query._kwargs_.get(name, ...) is ...:
                continue
            for part in template.relation.stated_parts_in(query=query):
                if not isinstance(part, Match):
                    continue
                grounding = self.grounding_of_part(part=part, template=template)
                if grounding.leaves_structure_open(
                    query=part
                ) or grounding.leaves_structure_of_a_part_open(query=part):
                    return True
        return False

    def conditions_a_query_with_open_parts(self, *, query: Match | OR) -> bool:
        """
        :param query: A query of the class of the circuit, or alternatives of them.
        :return: Whether the query has conditions of its own and
            :meth:`leaves_structure_of_a_part_open`, so that the conditions have to be
            separated from the pattern before the parts are given their structures.
        """
        return (
            isinstance(query, Match)
            and bool(query._conditions_beyond_implied_domains_)
            and self.leaves_structure_of_a_part_open(query=query)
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
                isinstance(query._kwargs_.get(name), (set, frozenset))
                for name, template in self.templates.items()
                if not template.relation.is_ordered
            )
        )

    def ground(self, *, query: Match | OR) -> StructureDistribution:
        """
        :param query: A query of the class of the circuit, or alternatives of them.
        :return: The distribution over the structures the query allows, the impossible
            ones left out.
        :raises NoPossibleStructureError: If every structure is impossible.
        :raises SameStructureTwiceError: If two alternatives allow the same structure.
        :raises StructureParameterModelsMissingError: If a condition constrains a
            parameter the class circuit does not model and there are no
            :attr:`parameter_models`.
        """
        self.field_generation.state_fields_to_generate(expression=query)
        alternatives = [
            self.structure_alternative(alternative=alternative)
            for alternative in self.alternatives(query=query)
        ]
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
        needs_parameter_models = any(
            alternative.needs_parameter_models(variables=variables)
            for alternative in alternatives
        )
        event = functools.reduce(
            operator.or_,
            (
                structure_event.fill_missing_variables_pure(variables=variables)
                & alternative.condition_event(
                    variables=variables, with_parameters=not needs_parameter_models
                )
                for alternative, structure_event in zip(alternatives, structure_events)
            ),
        )
        truncation = self.class_circuit.log_truncated(event=event)
        if truncation.log_probability == -np.inf:
            raise NoPossibleStructureError(query=query)
        distribution = StructureDistribution(
            circuit=truncation.distribution.marginal(
                variables=self.relational_circuit.position_variables
            ),
            alternatives=alternatives,
        )
        if not needs_parameter_models:
            return distribution
        return self.weighed_by_parameter_models(distribution=distribution, query=query)

    def structure_alternative(self, *, alternative: Match) -> StructureAlternative:
        """
        :param alternative: A query of the class of the circuit.
        :return: The alternative with the parts it states for every relation and its
            conditions.
        """
        conditions = alternative._conditions_beyond_implied_domains_
        return StructureAlternative(
            query=alternative,
            stated_parts={
                name: StatedParts.from_value(
                    value=alternative._kwargs_.get(name, ...),
                    template=template,
                    field_generation=self.field_generation,
                )
                for name, template in self.templates.items()
            },
            condition=StructureConditionTranslator(
                conditions_root=and_(*conditions) if conditions else None,
                owner_class=self.relational_circuit.class_,
                templates=self.templates,
            ),
        )

    def weighed_by_parameter_models(
        self, *, distribution: StructureDistribution, query: Match | OR
    ) -> StructureDistribution:
        """
        :param distribution: The distribution over the structures the query allows,
            without its conditions on parameters.
        :param query: The query.
        :return: The distribution over the most probable of the structures, each
            weighed by the probability the model of its parameters gives its condition
            on them.
        :raises NoPossibleStructureError: If no structure can satisfy the conditions.
        """
        structures = distribution.most_probable_structures(
            limits=self.open_structure_limits
        )
        for structure in structures:
            structure.log_weight += self.parameter_condition_log_probability(
                structure=structure
            )
        possible = [
            structure for structure in structures if structure.log_weight > -np.inf
        ]
        if not possible:
            raise NoPossibleStructureError(query=query)
        log_weights = np.array([structure.log_weight for structure in possible])
        return StructureDistribution(
            circuit=self.circuit_of_structures(
                variables=SortedSet(self.relational_circuit.position_variables),
                structures=possible,
                log_weights=log_weights - logsumexp(log_weights),
            ),
            alternatives=distribution.alternatives,
        )

    def circuit_of_structures(
        self,
        *,
        variables: SortedSet[Symbolic],
        structures: list[WeighedStructure],
        log_weights: npt.NDArray[np.float64],
    ) -> LayeredProbabilisticCircuit:
        """
        :param variables: The variables of the positions of every relation.
        :param structures: The structures.
        :param log_weights: The log of the probability of every structure.
        :return: The mixture that gives every structure its probability.
        """
        values_of_structures = [
            {
                variable: value
                for name, template in self.templates.items()
                for variable, value in template.position_values(
                    part_classes=structure.part_classes[name]
                ).items()
            }
            for structure in structures
        ]
        keys = [
            tuple(values[variable] for variable in variables)
            for values in values_of_structures
        ]
        node_of_value = [
            {value: node for node, value in enumerate(dict.fromkeys(column))}
            for column in zip(*keys)
        ]
        leaves = [
            SymbolicLayer.from_distributions(
                variable_index=index,
                distributions=[
                    SymbolicDistribution.from_probabilities_of_elements(
                        variable=variable, probabilities={value: 1.0}
                    )
                    for value in node_of_value[index]
                ],
            )
            for index, variable in enumerate(variables)
        ]
        products = ProductLayer.from_edges(
            child_layers=leaves,
            edges=InnerLayerEdges(
                nodes=np.repeat(np.arange(len(keys)), len(variables)),
                child_layer_indices=np.tile(np.arange(len(variables)), len(keys)),
                child_nodes=np.array(
                    [
                        node_of_value[index][value]
                        for key in keys
                        for index, value in enumerate(key)
                    ]
                ),
            ),
            number_of_nodes=len(keys),
        )
        root = SumLayer.from_entries(
            child_layers=[products],
            log_weights=SparseEntries(
                data=log_weights,
                rows=np.zeros(len(keys), dtype=np.int64),
                columns=np.arange(len(keys)),
            ),
            number_of_nodes=1,
        )
        return LayeredProbabilisticCircuit(variables=variables, root=root)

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

    def parameter_condition_log_probability(
        self, *, structure: WeighedStructure
    ) -> float:
        """
        :param structure: A structure of the relations of the circuit.
        :return: The log of the probability that the parameters of the structure
            satisfy its condition on them; 0 if it has none.
        :raises StructureParameterModelsMissingError: If the structure has a condition
            on its parameters and there are no :attr:`parameter_models`.
        """
        if structure.parameter_condition is None:
            return 0.0
        if self.parameter_models is None:
            raise StructureParameterModelsMissingError(query=structure.query)
        model = self.parameter_models.parameter_model(structure_query=structure.query)
        probability = model.probability(
            event=copy.deepcopy(structure.parameter_condition)
        )
        if probability <= 0.0:
            return -np.inf
        return float(np.log(probability))
