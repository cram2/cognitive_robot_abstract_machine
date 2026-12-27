"""
Conditions of a query that leaves its structure open, on the classes of the parts at the
positions of its relations and on the values of its parameters.
"""

from __future__ import annotations

import dataclasses
import functools
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property

from typing_extensions import TYPE_CHECKING

from krrood.entity_query_language.class_diagram_lookup import get_field_type_endpoint
from krrood.entity_query_language.core.base_expressions import SymbolicExpression
from krrood.entity_query_language.core.mapped_variable import (
    Attribute,
    IndexByValue,
    MappedVariable,
)
from krrood.entity_query_language.core.variable import InstantiatedVariable, Literal
from krrood.entity_query_language.factories import type_
from krrood.entity_query_language.operators.comparator import Comparator
from krrood.entity_query_language.operators.core_logical_operators import AND, OR, Not
from krrood.entity_query_language.predicate import HasType
from krrood.parametrization.random_events_translator import (
    WhereExpressionToRandomEventTranslator,
)
from krrood.random_events.product_algebra import Event, SimpleEvent
from krrood.random_events.set import SetElement
from krrood.random_events.sigma_algebra import AbstractCompositeSet
from krrood.random_events.variable import Variable, variable_from_name_and_type

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
        CollectionDistributionTemplate,
        RelationalProbabilisticCircuit,
    )

# %% positions of parts


@dataclass(kw_only=True)
class PartPosition:
    """
    A position in a relation, counted from 0 at its start, or from -1 at its end.
    """

    relation_name: str
    """
    The name of the relation.
    """

    index: int
    """
    The index of the position, negative for one counted from the end.
    """

    @property
    def is_counted_from_the_end(self) -> bool:
        """
        Whether the index counts from the end of the relation.
        """
        return self.index < 0

    @property
    def minimum_number_of_parts(self) -> int:
        """
        The fewest parts the relation holds when it has a part at the position.
        """
        return -self.index if self.is_counted_from_the_end else self.index + 1

    def index_from_the_start(self, *, number_of_parts: int) -> int | None:
        """
        :param number_of_parts: How many parts the relation holds.
        :return: The index of the position counted from the start; ``None`` if the
            relation has no part there.
        """
        if number_of_parts < self.minimum_number_of_parts:
            return None
        return (
            number_of_parts + self.index if self.is_counted_from_the_end else self.index
        )

    def is_past_the_last_part(
        self, *, part_classes: Mapping[str, Sequence[type]]
    ) -> bool:
        """
        :param part_classes: The classes of the parts of some relations, in order, keyed
            by the name of the relation.
        :return: Whether the relation of the position is among them and has no part at
            the position.
        """
        return (
            self.relation_name in part_classes
            and self.index_from_the_start(
                number_of_parts=len(part_classes[self.relation_name])
            )
            is None
        )


# %% translating the conditions of a structure


@dataclass(kw_only=True)
class ConditionOutcomes:
    """
    Where a condition is true and where it is false; it is neither where it is on a part
    that is missing, as for the evaluation of a query.
    """

    holds: Event
    """
    The event where the condition is true.
    """

    fails: Event
    """
    The event where the condition is false.
    """


@dataclass(kw_only=True)
class StructureConditionTranslator(WhereExpressionToRandomEventTranslator):
    """
    Translates the conditions of a query into an event over the classes of the parts at
    the positions of its relations and the parameters it compares with literals, as in
    ``type_(throw.steps[0]) == WindUp`` or ``HasType(variable=throw.steps[-1], ...)``.

    A negative index counts from the end; a condition on a part a relation lacks does
    not hold, negated or not.
    """

    owner_class: type
    """
    The class whose relations the conditions constrain.
    """

    templates: dict[str, CollectionDistributionTemplate]
    """
    The fitted template of every relation of :attr:`owner_class`, keyed by its name.
    """

    def translates(self, *, expression: SymbolicExpression) -> bool:
        """
        Unlike :meth:`WhereExpressionToRandomEventTranslator.translates`, also
        translates the conditions on the class of a part at a position.
        """
        return (
            self.is_part_class_comparison(expression=expression)
            or self.is_part_class_membership(expression=expression)
            or super().translates(expression=expression)
        )

    def is_part_class_comparison(self, *, expression: SymbolicExpression) -> bool:
        """
        :param expression: A part of the conditions.
        :return: Whether it compares the class of a part at a position with a class,
            for equality or inequality.
        """
        return (
            isinstance(expression, Comparator)
            and expression.operation in (operator.eq, operator.ne)
            and isinstance(expression.right, Literal)
            and isinstance(expression.right._value_, type)
            and self.class_position(subject=expression.left) is not None
        )

    def is_part_class_membership(self, *, expression: SymbolicExpression) -> bool:
        """
        :param expression: A part of the conditions.
        :return: Whether it is a :class:`~krrood.entity_query_language.predicate.HasType`
            of a part at a position.
        """
        return (
            isinstance(expression, InstantiatedVariable)
            and isinstance(expression._declared_factory_, type)
            and issubclass(expression._declared_factory_, HasType)
            and self.class_position(subject=expression) is not None
        )

    def constrained_subject(
        self, *, condition: SymbolicExpression
    ) -> SymbolicExpression:
        """
        Unlike :meth:`WhereExpressionToRandomEventTranslator.constrained_subject`, a
        :class:`~krrood.entity_query_language.predicate.HasType` is its own subject.
        """
        if self.is_part_class_membership(expression=condition):
            return condition
        return super().constrained_subject(condition=condition)

    @cached_property
    def variables(self) -> dict[SymbolicExpression, Variable]:
        """
        Unlike :attr:`WhereExpressionToRandomEventTranslator.variables`, leaves out the
        class of a part counted from the end, which no single variable stands for.
        """
        return {
            subject: self.subject_variable(subject=subject)
            for subject in self.subjects
            if not self.is_counted_from_the_end(subject=subject)
        }

    @cached_property
    def subjects_counted_from_the_end(self) -> list[SymbolicExpression]:
        """
        The classes of the parts at positions counted from the end that the conditions
        constrain.
        """
        return [
            subject
            for subject in self.subjects
            if self.is_counted_from_the_end(subject=subject)
        ]

    def is_counted_from_the_end(self, *, subject: SymbolicExpression) -> bool:
        """
        :param subject: The subject of a condition.
        :return: Whether it is the class of a part at a position counted from the end.
        """
        position = self.class_position(subject=subject)
        return position is not None and position.is_counted_from_the_end

    def unconstrained_simple_event(self) -> SimpleEvent:
        """
        Unlike
        :meth:`WhereExpressionToRandomEventTranslator.unconstrained_simple_event`, also
        leaves every position of a relation a condition counts from the end on its
        full domain.
        """
        return SimpleEvent.from_data(
            {
                variable: variable.domain
                for variable in [*self.variables.values(), *self.positions]
            }
        )

    def subject_variable(self, *, subject: SymbolicExpression) -> Variable:
        """
        Unlike :meth:`WhereExpressionToRandomEventTranslator.subject_variable`, gives
        the class of a part the variable of its position, as
        :meth:`CollectionAssociation.position_variables` gives it.
        """
        position = self.class_position(subject=subject)
        if position is None:
            return self.parameter_variable(subject=subject)
        return self.position_variable(position=position)

    def position_variable(self, *, position: PartPosition) -> Variable:
        """
        :param position: A position of a relation.
        :return: The variable of the last of the fewest positions the relation fills
            when it has a part at the position, which is the position itself if it is
            counted from the start.
        """
        index = position.minimum_number_of_parts - 1
        return self.templates[position.relation_name].relation.position_variables(
            maximum_number_of_parts=index
        )[index]

    def parameter_variable(self, *, subject: SymbolicExpression) -> Variable:
        """
        :param subject: An attribute a condition compares with a literal.
        :return: The variable of the attribute, typed as the first class a part at its
            position may be of declares it where the declared class of the part does
            not, as for a field of a subclass.
        """
        rooted = subject._variable_rooted_
        position = self.owning_part_position(subject=subject)
        if rooted._type_ is not None or position is None:
            return super().subject_variable(subject=subject)
        attribute_names = self.attribute_names_below_part(subject=subject)
        for part_circuit in self.templates[position.relation_name].part_class_templates:
            declared_type = self.declared_type(
                circuit=part_circuit, attribute_names=attribute_names
            )
            if declared_type is not None:
                return variable_from_name_and_type(rooted._name_, declared_type)
        return super().subject_variable(subject=subject)

    def attribute_names_below_part(self, *, subject: SymbolicExpression) -> list[str]:
        """
        :param subject: An attribute of a part at a position.
        :return: The names of the attributes that lead from the part to the subject,
            without the positions in the relations of the part.
        """
        attribute_names = []
        while (
            isinstance(subject, MappedVariable)
            and self.position_of_part(part=subject) is None
        ):
            if isinstance(subject, Attribute):
                attribute_names.insert(0, subject._attribute_name_)
            subject = subject._child_
        return attribute_names

    @staticmethod
    def declared_type(
        *, circuit: RelationalProbabilisticCircuit, attribute_names: list[str]
    ) -> type | None:
        """
        :param circuit: The circuit of the class of a part.
        :param attribute_names: The names of attributes that lead from the part, those
            behind a relation of the part belonging to a part of that relation.
        :return: The type the first class that has the attribute they lead to declares
            for it; ``None`` if there is no such class.
        """
        relation_name, *names_in_relation = attribute_names
        template = circuit.collection_distribution_templates.get(relation_name)
        if template is None or not names_in_relation:
            return functools.reduce(
                get_field_type_endpoint, attribute_names, circuit.class_
            )
        declared_types = (
            StructureConditionTranslator.declared_type(
                circuit=part_circuit, attribute_names=names_in_relation
            )
            for part_circuit in template.part_class_templates
        )
        return next(
            (
                declared_type
                for declared_type in declared_types
                if declared_type is not None
            ),
            None,
        )

    def class_position(self, *, subject: SymbolicExpression) -> PartPosition | None:
        """
        :param subject: The subject of a condition.
        :return: The position of the part whose class the subject is, or of which it
            is a :class:`~krrood.entity_query_language.predicate.HasType`; ``None``
            for any other subject.
        """
        if not isinstance(subject, InstantiatedVariable):
            return None
        if subject._declared_factory_ is type_:
            (part,) = subject._kwargs_.values()
            return self.position_of_part(part=part)
        if isinstance(subject._declared_factory_, type) and issubclass(
            subject._declared_factory_, HasType
        ):
            return self.position_of_part(part=subject._kwargs_["variable"])
        return None

    def position_of_part(self, *, part: SymbolicExpression) -> PartPosition | None:
        """
        :param part: An expression.
        :return: The position, if the expression is the part at a position of a
            relation of :attr:`owner_class`, or the part of a relation of one part.
        """
        if (
            isinstance(part, Attribute)
            and part._owner_class_ is self.owner_class
            and part._attribute_name_ in self.templates
            and self.templates[part._attribute_name_].relation.holds_one_part
        ):
            return PartPosition(relation_name=part._attribute_name_, index=0)
        if not isinstance(part, IndexByValue) or type(part._key_) is not int:
            return None
        relation = part._child_
        if (
            not isinstance(relation, Attribute)
            or relation._owner_class_ is not self.owner_class
            or relation._attribute_name_ not in self.templates
        ):
            return None
        return PartPosition(relation_name=relation._attribute_name_, index=part._key_)

    def owning_part_position(
        self, *, subject: SymbolicExpression
    ) -> PartPosition | None:
        """
        :param subject: An attribute a condition compares with a literal.
        :return: The position of the part the attribute belongs to; ``None`` for an
            attribute of no part at a position.
        """
        while isinstance(subject, MappedVariable):
            position = self.position_of_part(part=subject)
            if position is not None:
                return position
            subject = subject._child_
        return None

    def _translate_expression(self, *, expression: SymbolicExpression) -> Event:
        """
        Unlike :meth:`WhereExpressionToRandomEventTranslator._translate_expression`,
        also translates conditions on the class of a part at a position, and gives a
        condition on a missing part the outcome a query gives it.
        """
        return self.outcomes(expression=expression).holds

    def outcomes(self, *, expression: SymbolicExpression) -> ConditionOutcomes:
        """
        :param expression: A condition.
        :return: Where it is true and where it is false when a query evaluates it.
        """
        if isinstance(expression, Not):
            negated = self.outcomes(expression=expression._child_)
            return ConditionOutcomes(holds=negated.fails, fails=negated.holds)
        if isinstance(expression, (AND, OR)):
            return self.outcomes_of_operands(expression=expression)
        if self.is_part_class_membership(
            expression=expression
        ) or self.is_part_class_comparison(expression=expression):
            return self.outcomes_of_class_condition(expression=expression)
        holds = super()._translate_expression(expression=expression)
        fails = self.complement(event=holds)
        if not self.translates(expression=expression):
            return ConditionOutcomes(holds=holds, fails=fails)
        subject = self.constrained_subject(condition=expression)
        if self.owning_part_position(subject=subject) is None:
            return ConditionOutcomes(holds=holds, fails=fails)
        has_parameter = self.parameter_presence(subject=subject)
        return ConditionOutcomes(
            holds=holds & has_parameter, fails=fails & has_parameter
        )

    def outcomes_of_operands(self, *, expression: AND | OR) -> ConditionOutcomes:
        """
        :param expression: A conjunction or disjunction.
        :return: Its outcomes: that of the left operand where it decides the condition
            or is neither true nor false, that of the right operand elsewhere.
        """
        left = self.outcomes(expression=expression.left)
        right = self.outcomes(expression=expression.right)
        if isinstance(expression, AND):
            return ConditionOutcomes(
                holds=left.holds & right.holds,
                fails=left.fails | (left.holds & right.fails),
            )
        return ConditionOutcomes(
            holds=left.holds | (left.fails & right.holds),
            fails=left.fails & right.fails,
        )

    def complement(self, *, event: Event) -> Event:
        """
        :param event: An event over the variables of the conditions.
        :return: Where the event does not hold.
        """
        return self.unconstrained_event() if event.is_empty() else event.complement()

    def outcomes_of_class_condition(
        self, *, expression: SymbolicExpression
    ) -> ConditionOutcomes:
        """
        :param expression: A condition on the class of a part at a position.
        :return: The structures whose part is of a class that satisfies it, and those
            whose part is of any other class.
        """
        position = self.class_position(
            subject=self.constrained_subject(condition=expression)
        )
        part_classes = self.templates[position.relation_name].relation.part_classes
        admitted_classes = self.admitted_classes(expression=expression)
        return ConditionOutcomes(
            holds=self.part_class_event(
                position=position, admitted_classes=admitted_classes
            ),
            fails=self.part_class_event(
                position=position,
                admitted_classes=[
                    part_class
                    for part_class in part_classes
                    if part_class not in admitted_classes
                ],
            ),
        )

    def admitted_classes(self, *, expression: SymbolicExpression) -> list[type]:
        """
        :param expression: A condition on the class of a part at a position.
        :return: The classes of the part's relation for which the condition holds.
        """
        position = self.class_position(
            subject=self.constrained_subject(condition=expression)
        )
        part_classes = self.templates[position.relation_name].relation.part_classes
        if self.is_part_class_membership(expression=expression):
            types_ = expression._kwargs_["types_"]
            return [
                part_class
                for part_class in part_classes
                if issubclass(part_class, types_)
            ]
        return [
            part_class
            for part_class in part_classes
            if expression.operation(part_class, expression.right._value_)
        ]

    def parameter_presence(self, *, subject: SymbolicExpression) -> Event:
        """
        :param subject: A parameter of a part at a position.
        :return: The structures that have the part, of a class that declares the
            parameter.
        """
        position = self.owning_part_position(subject=subject)
        if self.is_parameter_some_part_classes_lack(subject=subject):
            return self.part_class_event(
                position=position,
                admitted_classes=self.declaring_part_classes(subject=subject),
            )
        return self.classes_at_position(
            variable=self.position_variable(position=position),
            admitted_classes=self.templates[
                position.relation_name
            ].relation.part_classes,
        )

    def classes_at_position(
        self, *, variable: Variable, admitted_classes: Sequence[type]
    ) -> Event:
        """
        :param variable: The variable of a position of a relation.
        :param admitted_classes: The classes the part at the position may be of.
        :return: The structures that have such a part at the position.
        """
        result = self.unconstrained_simple_event()
        result[variable] &= variable.make_value(value=list(admitted_classes))
        return result.as_composite_set()

    def part_class_event(
        self, *, position: PartPosition, admitted_classes: Sequence[type]
    ) -> Event:
        """
        :param position: A position of a relation, whose positions are all
            :attr:`positions` if it is counted from the end.
        :param admitted_classes: The classes the part at the position may be of.
        :return: The structures that have a part of these classes at the position, for
            every number of parts of the relation.
        """
        if not position.is_counted_from_the_end:
            return self.classes_at_position(
                variable=self.position_variable(position=position),
                admitted_classes=admitted_classes,
            )
        template = self.templates[position.relation_name]
        part_classes = list(template.relation.part_classes)
        events = []
        for number_of_parts in range(template.maximum_number_of_parts + 1):
            index = position.index_from_the_start(number_of_parts=number_of_parts)
            if index is None:
                continue
            events.append(
                template.sequence_event(
                    classes_at_positions=[
                        admitted_classes if place == index else part_classes
                        for place in range(number_of_parts)
                    ]
                )
            )
        return template.event_union(events=events).fill_missing_variables_pure(
            variables=self.unconstrained_simple_event().variables
        )

    def is_parameter_some_part_classes_lack(
        self, *, subject: SymbolicExpression
    ) -> bool:
        """
        :param subject: The subject of a condition.
        :return: Whether it is a parameter of a part at a position that some class of
            the part's relation does not declare.
        """
        position = self.owning_part_position(subject=subject)
        return (
            self.class_position(subject=subject) is None
            and position is not None
            and len(self.declaring_part_classes(subject=subject))
            < len(self.templates[position.relation_name].relation.part_classes)
        )

    def declaring_part_classes(self, *, subject: SymbolicExpression) -> list[type]:
        """
        :param subject: An attribute of a part at a position.
        :return: The classes of the part's relation that declare the attribute.
        """
        attribute_names = self.attribute_names_below_part(subject=subject)
        template = self.templates[
            self.owning_part_position(subject=subject).relation_name
        ]
        return [
            part_circuit.class_
            for part_circuit in template.part_class_templates
            if self.declared_type(circuit=part_circuit, attribute_names=attribute_names)
            is not None
        ]

    @cached_property
    def positions(self) -> dict[Variable, PartPosition]:
        """
        The position of the part whose class every variable of the conditions on part
        classes stands for, and every position of a relation whose structures the
        conditions constrain as a whole.
        """
        relations_constrained_as_a_whole = {
            self.class_position(subject=subject).relation_name
            for subject in self.subjects_counted_from_the_end
        } | {
            self.owning_part_position(subject=subject).relation_name
            for subject in self.subjects
            if self.is_parameter_some_part_classes_lack(subject=subject)
            and self.owning_part_position(subject=subject).is_counted_from_the_end
        }
        positions_of_parameters = [
            self.owning_part_position(subject=subject)
            for subject in self.subjects
            if self.class_position(subject=subject) is None
            and self.owning_part_position(subject=subject) is not None
        ]
        return {
            **{
                self.position_variable(position=position): dataclasses.replace(
                    position, index=position.minimum_number_of_parts - 1
                )
                for position in positions_of_parameters
            },
            **{
                variable: self.class_position(subject=subject)
                for subject, variable in self.variables.items()
                if self.class_position(subject=subject) is not None
            },
            **{
                variable: PartPosition(relation_name=relation_name, index=index)
                for relation_name in relations_constrained_as_a_whole
                for index, variable in enumerate(
                    self.templates[relation_name].position_variables
                )
            },
        }

    @cached_property
    def parameter_positions(self) -> dict[Variable, PartPosition | None]:
        """
        The position of the part every parameter variable of the conditions belongs to;
        ``None`` for a parameter of the owner itself.
        """
        return {
            variable: self.owning_part_position(subject=subject)
            for subject, variable in self.variables.items()
            if variable not in self.positions
        }

    @cached_property
    def event(self) -> Event:
        """
        The event that holds exactly where the conditions hold.
        """
        return self.translate()

    def admits(self, *, part_classes: Mapping[str, Sequence[type]]) -> bool:
        """
        :param part_classes: The classes of the parts of some relations, in order, keyed
            by the name of the relation.
        :return: Whether a structure whose parts of these relations are of these classes
            can satisfy the conditions for some value of its parameters.
        """
        if self.conditions_root is None:
            return True
        return any(
            self.simple_set_admits(simple_set=simple_set, part_classes=part_classes)
            for simple_set in self.event.simple_sets
        )

    def simple_set_admits(
        self, *, simple_set: SimpleEvent, part_classes: Mapping[str, Sequence[type]]
    ) -> bool:
        """
        :param simple_set: A simple set of :attr:`event`.
        :param part_classes: The classes of the parts of some relations, in order, keyed
            by the name of the relation.
        :return: Whether the simple set holds the classes at the positions of these
            relations and constrains no parameter of a part they lack.
        """
        return all(
            simple_set[variable].contains(
                item=self.part_class_value(variable=variable, part_classes=part_classes)
            )
            for variable in simple_set.variables
            if variable in self.positions
            and self.positions[variable].relation_name in part_classes
        ) and all(
            simple_set[variable].complement().is_empty()
            for variable in simple_set.variables
            if variable in self.parameter_positions
            and self.parameter_positions[variable] is not None
            and self.parameter_positions[variable].is_past_the_last_part(
                part_classes=part_classes
            )
        )

    def parameter_condition(
        self, *, part_classes: Mapping[str, Sequence[type]]
    ) -> Event | None:
        """
        :param part_classes: The classes of the parts of every relation of a structure
            the conditions :meth:`admit <admits>`, in order, keyed by the name of the
            relation.
        :return: The event over the parameters of the structure that holds exactly
            where the conditions hold for it; ``None`` if it holds everywhere.

        .. note:: A condition on a parameter of a part the structure lacks does not
            hold, negated or not.
        """
        parameters = [
            variable
            for variable, position in self.parameter_positions.items()
            if position is None
            or not position.is_past_the_last_part(part_classes=part_classes)
        ]
        if not parameters:
            return None
        condition = functools.reduce(
            operator.or_,
            (
                self.parameter_event(
                    simple_set=simple_set,
                    parameters=parameters,
                    part_classes=part_classes,
                )
                for simple_set in self.event.simple_sets
                if self.simple_set_admits(
                    simple_set=simple_set, part_classes=part_classes
                )
            ),
        )
        if not condition.is_empty() and condition.complement().is_empty():
            return None
        return condition

    def parameter_event(
        self,
        *,
        simple_set: SimpleEvent,
        parameters: Sequence[Variable],
        part_classes: Mapping[str, Sequence[type]],
    ) -> Event:
        """
        :param simple_set: A simple set of :attr:`event`.
        :param parameters: The parameter variables of the parts a structure has.
        :param part_classes: The classes of the parts of every relation of the
            structure, in order, keyed by the name of the relation.
        :return: The event over the parameters where the simple set holds, one counted
            from either end satisfying the constraints of both.
        """
        result = SimpleEvent.from_data({})
        for variable in parameters:
            parameter = self.parameter_counted_from_the_start(
                variable=variable, part_classes=part_classes
            )
            result[parameter] = (
                result[parameter] & simple_set[variable]
                if parameter in result.variables
                else simple_set[variable]
            )
        return result.as_composite_set()

    def parameter_counted_from_the_start(
        self, *, variable: Variable, part_classes: Mapping[str, Sequence[type]]
    ) -> Variable:
        """
        :param variable: A parameter variable of the conditions, of a part the
            structure has, if of a part at all.
        :param part_classes: The classes of the parts of every relation of a structure,
            in order, keyed by the name of the relation.
        :return: The variable, named for the position of its part counted from the
            start in that structure.
        """
        position = self.parameter_positions[variable]
        if position is None or not position.is_counted_from_the_end:
            return variable
        relation = self.templates[position.relation_name].relation
        index = position.index_from_the_start(
            number_of_parts=len(part_classes[position.relation_name])
        )
        name = relation.position_name(index=index) + variable.name.removeprefix(
            relation.position_name(index=position.index)
        )
        return dataclasses.replace(variable, name=name)

    def part_class_value(
        self, *, variable: Variable, part_classes: Mapping[str, Sequence[type]]
    ) -> SetElement:
        """
        :param variable: The variable of a position of a relation in ``part_classes``.
        :param part_classes: The classes of the parts of some relations, in order, keyed
            by the name of the relation.
        :return: The value of the variable: the class of the part at its position.
        """
        position = self.positions[variable]
        classes = part_classes[position.relation_name]
        relation = self.templates[position.relation_name].relation
        value = relation.positions_of_part_classes(
            part_classes=classes,
            number_of_positions=max(position.index, len(classes)) + 1,
        )[position.index]
        return variable.make_value(value=value).simple_sets[0]
