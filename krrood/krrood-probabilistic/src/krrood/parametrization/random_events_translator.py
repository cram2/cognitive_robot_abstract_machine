"""
Translation of the where clause of an entity query into a random event.
"""

from __future__ import annotations

import dataclasses
import itertools
import operator
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property
from typing_extensions import assert_never, Self, TYPE_CHECKING

import numpy as np

import krrood.random_events
import krrood.random_events.variable
from krrood.entity_query_language.core.base_expressions import (
    BinaryExpression,
    SymbolicExpression,
)
from krrood.entity_query_language.factories import and_
from krrood.entity_query_language.operators.causal import CausesEffect
from krrood.entity_query_language.core.variable import Literal
from krrood.entity_query_language.operators.comparator import Comparator
from krrood.entity_query_language.operators.core_logical_operators import OR, AND, Not
from krrood.entity_query_language.operators.logical_quantifiers import (
    QuantifiedConditional,
)
from krrood.entity_query_language.query.operations import Where
from krrood.parametrization.exceptions import (
    WhereExpressionHasNoRandomEventRepresentation,
    WhereExpressionIsFirstOrder,
)
import krrood.random_events.interval
from krrood.random_events.interval import closed_open, closed
from krrood.random_events.product_algebra import Event, SimpleEvent

if TYPE_CHECKING:
    from krrood.entity_query_language.factories import ConditionType

# %% translating a where expression into a random event


@dataclass(kw_only=True)
class ConditionTranslator(ABC):
    """
    Translates the conditions of a query into a random event.

    The conditions may have any propositional shape. Quantified conditions are refused,
    since a product algebra constrains a fixed set of variables and states nothing about
    the objects a quantifier ranges over.
    """

    conditions_root: ConditionType | None
    """
    The conditions to translate; ``None`` for a query without conditions.
    """

    @cached_property
    def subjects(self) -> list[SymbolicExpression]:
        """
        What every condition of the query that this translator translates constrains,
        each once, in the order of the query: the left side of a comparison, and any
        other condition itself.
        """
        if self.conditions_root is None:
            return []
        subjects = {
            id(subject): subject
            for subject in (
                condition.left if isinstance(condition, BinaryExpression) else condition
                for condition in itertools.chain(
                    [self.conditions_root], self.conditions_root._descendants_
                )
                if self.translates(expression=condition)
            )
        }
        return list(subjects.values())

    @cached_property
    def variables(
        self,
    ) -> dict[SymbolicExpression, krrood.random_events.variable.Variable]:
        """
        The random variable that stands for every one of the :attr:`subjects`.
        """
        return {
            subject: self.subject_variable(subject=subject) for subject in self.subjects
        }

    @abstractmethod
    def translates(self, *, expression: SymbolicExpression) -> bool:
        """
        :param expression: A part of the query that is not a logical operator.
        :return: Whether the expression is a condition this translator gives an event.
        """

    @staticmethod
    def is_attribute_comparison(*, expression: SymbolicExpression) -> bool:
        """
        :param expression: A part of the query.
        :return: Whether it compares an attribute with a literal.
        """
        return (
            isinstance(expression, BinaryExpression)
            and expression._is_literal_comparator_()
        )

    def subject_variable(
        self, *, subject: SymbolicExpression
    ) -> krrood.random_events.variable.Variable:
        """
        :param subject: One of the :attr:`subjects`.
        :return: The random variable that stands for the subject.
        """
        rooted = subject._variable_rooted_
        return krrood.random_events.variable.variable_from_name_and_type(
            rooted._name_, rooted._type_
        )

    def is_expressible(self, *, expression: SymbolicExpression) -> bool:
        """
        :param expression: A condition.
        :return: Whether a random event represents it. The effect of a causal query
            counts as such, since it cannot be left out of the query.
        """
        if isinstance(expression, QuantifiedConditional):
            return False
        if isinstance(expression, (AND, OR)):
            return self.is_expressible(
                expression=expression.left
            ) and self.is_expressible(expression=expression.right)
        if isinstance(expression, Not):
            return self.is_expressible(expression=expression._child_)
        return isinstance(expression, (CausesEffect, Literal)) or self.translates(
            expression=expression
        )

    def without_inexpressible_conditions(self) -> Self:
        """
        :return: The translator of those of the conditions that hold together which
            :meth:`is_expressible`; its event holds wherever all of them hold.
        """
        if self.conditions_root is None:
            return self
        conditions = Where.split_conjunctions(conditions=[self.conditions_root])
        expressible = [
            condition
            for condition in conditions
            if self.is_expressible(expression=condition)
        ]
        if len(expressible) == len(conditions):
            return self
        return dataclasses.replace(
            self, conditions_root=and_(*expressible) if expressible else None
        )

    def translate(self) -> Event:
        """
        :return: The random event that corresponds to the query.
        :raises WhereExpressionIsFirstOrder: When the query quantifies over a variable.
        :raises WhereExpressionHasNoRandomEventRepresentation: When a part of the query
            constrains nothing that a random event variable stands for.
        """
        return self._translate_expression(expression=self.conditions_root).simplify()

    @abstractmethod
    def _translate_expression(self, *, expression: SymbolicExpression) -> Event:
        """
        :param expression: An expression of any propositional shape.
        :return: The random event that holds exactly where the expression holds.
        :raises WhereExpressionIsFirstOrder: When the expression quantifies over a
            variable.
        :raises WhereExpressionHasNoRandomEventRepresentation: When the expression
            constrains nothing that a random event variable stands for.
        """

    def _translate_condition(self, *, expression: SymbolicExpression) -> Event:
        """
        Like :meth:`_translate_expression`, but for an expression that is no
        conjunction, disjunction or negation.
        """
        if isinstance(expression, QuantifiedConditional):
            raise WhereExpressionIsFirstOrder(where_expression=expression)

        if isinstance(expression, CausesEffect):
            return self._translate_expression(expression=expression._child_)

        if isinstance(expression, Literal):
            return (
                self.unconstrained_event()
                if expression._value_
                else self.impossible_event()
            )

        if not self.translates(expression=expression):
            raise WhereExpressionHasNoRandomEventRepresentation(
                where_expression=expression
            )

        return self._translate_comparator(comparator=expression)

    def complement(self, *, event: Event) -> Event:
        """
        :param event: An event over the :attr:`event_variables`, or the empty event.
        :return: Where the event does not hold.
        """
        return self.unconstrained_event() if event.is_empty() else event.complement()

    def _translate_comparator(self, *, comparator: Comparator) -> Event:
        """
        Translate a comparison between a variable and a literal into a random event.

        The event is built over every variable of the query rather than over the
        compared one alone, because the product algebra combines events by the variables
        they already carry and would otherwise drop the variables an operand does not
        mention.

        :param comparator: The comparison to translate.
        :return: The random event that holds exactly where the comparison holds.
        """
        result = self.unconstrained_simple_event()
        variable = self.variables[comparator.left]

        if isinstance(comparator.right._value_, type(Ellipsis)):
            return result.as_composite_set()

        match comparator.operation:
            case operator.eq:
                self._translate_equal(
                    comparator=comparator,
                    parametrization_variable=variable,
                    result=result,
                )
            case operator.ne:
                self._translate_not_equal(
                    comparator=comparator,
                    parametrization_variable=variable,
                    result=result,
                )
            case operator.gt:
                self._translate_greater_than(
                    comparator=comparator,
                    parametrization_variable=variable,
                    result=result,
                )
            case operator.lt:
                self._translate_less_than(
                    comparator=comparator,
                    parametrization_variable=variable,
                    result=result,
                )
            case operator.ge:
                self._translate_greater_than_or_equal(
                    comparator=comparator,
                    parametrization_variable=variable,
                    result=result,
                )
            case operator.le:
                self._translate_less_than_or_equal(
                    comparator=comparator,
                    parametrization_variable=variable,
                    result=result,
                )
            case _:
                assert_never(comparator.operation)

        return result.as_composite_set()

    @property
    def event_variables(self) -> list[krrood.random_events.variable.Variable]:
        """
        The variables of the events this translator gives.
        """
        return list(self.variables.values())

    def unconstrained_simple_event(self) -> SimpleEvent:
        """
        :return: The simple event that leaves every one of the :attr:`event_variables`
            on its full domain.
        """
        return SimpleEvent.universal_event(variables=self.event_variables)

    def unconstrained_event(self) -> Event:
        """
        :return: The event that holds everywhere, the identity of intersection.
        """
        return self.unconstrained_simple_event().as_composite_set()

    def impossible_event(self) -> Event:
        """
        :return: The event that holds nowhere, the identity of union.
        """
        return self.unconstrained_event().complement()

    def _translate_equal(
        self,
        *,
        comparator: Comparator,
        parametrization_variable: krrood.random_events.variable.Variable,
        result: SimpleEvent,
    ) -> None:
        """
        Restrict the variable in ``result`` to the value it is compared to.
        """
        result[parametrization_variable] &= parametrization_variable.make_value(
            value=comparator.right._value_
        )

    def _translate_not_equal(
        self,
        *,
        comparator: Comparator,
        parametrization_variable: krrood.random_events.variable.Variable,
        result: SimpleEvent,
    ) -> None:
        """
        Restrict the variable in ``result`` to every value but the one it is compared
        to.
        """
        result[parametrization_variable] &= parametrization_variable.make_value(
            value=comparator.right._value_
        ).complement()

    def _translate_greater_than(
        self,
        *,
        comparator: Comparator,
        parametrization_variable: krrood.random_events.variable.Variable,
        result: SimpleEvent,
    ) -> None:
        """
        Restrict the variable in ``result`` to the values above the one it is compared
        to.
        """
        result[parametrization_variable] &= krrood.random_events.interval.open(
            comparator.right._value_, np.inf
        )

    def _translate_less_than(
        self,
        *,
        comparator: Comparator,
        parametrization_variable: krrood.random_events.variable.Variable,
        result: SimpleEvent,
    ) -> None:
        """
        Restrict the variable in ``result`` to the values below the one it is compared
        to.
        """
        result[parametrization_variable] &= closed_open(
            -np.inf,
            comparator.right._value_,
        )

    def _translate_less_than_or_equal(
        self,
        *,
        comparator: Comparator,
        parametrization_variable: krrood.random_events.variable.Variable,
        result: SimpleEvent,
    ) -> None:
        """
        Restrict the variable in ``result`` to the values up to the one it is compared
        to.
        """
        result[parametrization_variable] &= closed(
            -np.inf,
            comparator.right._value_,
        )

    def _translate_greater_than_or_equal(
        self,
        *,
        comparator: Comparator,
        parametrization_variable: krrood.random_events.variable.Variable,
        result: SimpleEvent,
    ) -> None:
        """
        Restrict the variable in ``result`` to the values from the one it is compared to
        on.
        """
        result[parametrization_variable] &= closed(
            comparator.right._value_,
            np.inf,
        )


@dataclass(kw_only=True)
class AttributeConditionTranslator(ConditionTranslator):
    """
    Translates conditions that compare attributes with literals.
    """

    def translates(self, *, expression: SymbolicExpression) -> bool:
        return self.is_attribute_comparison(expression=expression)

    def _translate_expression(self, *, expression: SymbolicExpression) -> Event:
        if isinstance(expression, AND):
            return self._translate_expression(
                expression=expression.left
            ) & self._translate_expression(expression=expression.right)

        if isinstance(expression, OR):
            return self._translate_expression(
                expression=expression.left
            ) | self._translate_expression(expression=expression.right)

        if isinstance(expression, Not):
            return self.complement(
                event=self._translate_expression(expression=expression._child_)
            )

        return self._translate_condition(expression=expression)
