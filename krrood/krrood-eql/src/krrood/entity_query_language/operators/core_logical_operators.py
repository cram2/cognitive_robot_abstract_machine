"""
This module defines the core logical operators for the Entity Query Language.

It contains implementations of basic logical operations like AND, OR, and NOT.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

from typing_extensions import Iterable, Optional, TYPE_CHECKING

from krrood.entity_query_language.core.base_expressions import (
    TruthValuedExpression,
    TruthValueOperator,
    UnaryExpression,
    OperationResult,
    BinaryExpression,
    SymbolicExpression,
    BinaryExpression,
    SymbolicExpression,
)
from krrood.entity_query_language.core.variable import Literal

if TYPE_CHECKING:
    from krrood.entity_query_language.factories import ConditionType
    from krrood.entity_query_language.query.unstated_field_generation import (
        UnstatedFieldGeneration,
    )


@dataclass(kw_only=True, eq=False, repr=False)
class LogicalOperator(TruthValuedExpression, TruthValueOperator, ABC):
    """
    A symbolic operation that can be used to combine multiple symbolic expressions using
    logical constraints on their truth values.

    Examples are conjunction (AND), disjunction (OR), negation (NOT), and conditional
    quantification (ForALL, Exists).
    """

    @property
    def _name_(self):
        return self.__class__.__name__


@dataclass(kw_only=True, eq=False, repr=False)
class Not(LogicalOperator, UnaryExpression):
    """
    The logical negation of a symbolic expression.

    Its truth value is the opposite of its child's truth value. This is used when you
    want bindings that satisfy the negated condition (i.e., that doesn't satisfy the
    original condition).
    """

    def _evaluate__(
        self,
        *,
        sources: OperationResult,
    ) -> Iterable[OperationResult]:

        for child_result in self._evaluate_child_as_condition_(
            child=self._child_, sources=sources
        ):
            # Include child_result as previous so the satisfaction-tracking chain extends
            # through the negated child's evaluation, keeping ancestor conditions
            # reachable in the result chain.
            yield self._build_operation_result_with_truth_(
                truth=child_result.is_false,
                bindings=child_result.bindings,
                child_result=child_result,
            )


@dataclass(kw_only=True, eq=False, repr=False)
class LogicalBinaryOperator(LogicalOperator, BinaryExpression, ABC):
    """
    Abstract base class for logical operators that take two operands (i.e. have two
    children) only.
    """

    def evaluate_right(self, *, sources: OperationResult) -> Iterable[OperationResult]:
        """
        Evaluate the right operand.

        :param sources: The current OperationResult to use during evaluation.
        :return: The new bindings after evaluating the right operand.
        """
        for right_value in self._evaluate_child_as_condition_(
            child=self.right, sources=sources
        ):
            yield self._build_operation_result_with_truth_(
                truth=right_value.is_true,
                bindings=right_value.bindings,
                child_result=right_value,
            )

    def evaluate_without_left_result(
        self, *, sources: OperationResult
    ) -> Iterable[OperationResult]:
        """
        Evaluate the operator where its left operand gave no result.

        :param sources: The current OperationResult to use during evaluation.
        :return: False if a variable of the left operand has no values; no result if
            they have, but lack the part the operand is about.
        """
        if all(
            any(True for _ in leaf._evaluate_(sources=sources))
            for leaf in self.left._leaves_
        ):
            return
        yield self._build_operation_result_with_truth_(
            truth=False, bindings=sources.bindings, child_result=sources
        )


@dataclass(kw_only=True, eq=False, repr=False)
class AND(LogicalBinaryOperator):
    """
    A symbolic AND operation that can be used to combine multiple symbolic expressions.
    """

    def _evaluate__(
        self,
        *,
        sources: OperationResult,
    ) -> Iterable[OperationResult]:

        yielded: bool = False
        for left_value in self._evaluate_child_as_condition_(
            child=self.left, sources=sources
        ):
            yielded = True
            if left_value.is_false:
                yield self._build_operation_result_with_truth_(
                    truth=False, bindings=left_value.bindings, child_result=left_value
                )
            else:
                yield from self.evaluate_right(sources=left_value)
        if not yielded:
            yield from self.evaluate_without_left_result(sources=sources)


@dataclass(kw_only=True, eq=False, repr=False)
class OR(LogicalBinaryOperator):
    """
    A logical OR operator that evaluates the right operand only when the left operand is
    False.

    It is like an 'ElseIf`.
    """

    def _state_fields_to_generate_(
        self, *, generation: UnstatedFieldGeneration
    ) -> None:
        """
        Unlike :meth:`HasExpression._state_fields_to_generate_`, every alternative
        states its fields.
        """
        self.left._state_fields_to_generate_(generation=generation)
        self.right._state_fields_to_generate_(generation=generation)

    def _evaluate__(
        self,
        *,
        sources: OperationResult,
    ) -> Iterable[OperationResult]:
        """
        Evaluate the left operand, if it is False, then evaluate the right operand.

        :param sources: The current OperationResult to use for evaluation.
        :return: The new bindings after evaluating the left operand (and possibly right
            operand).
        """
        yielded: bool = False
        for left_value in self._evaluate_child_as_condition_(
            child=self.left, sources=sources
        ):
            yielded = True
            if left_value.is_false:
                yield from self.evaluate_right(sources=left_value)
            else:
                yield self._build_operation_result_with_truth_(
                    truth=True, bindings=left_value.bindings, child_result=left_value
                )
        if not yielded:
            yield from self.evaluate_without_left_result(sources=sources)


@dataclass(kw_only=True, eq=False, repr=False)
class Implies(OR):
    """
    The implication of a consequent by an antecedent: the disjunction of the negated
    antecedent and the consequent, which is evaluated only where the antecedent holds.
    """

    @classmethod
    def from_operands(
        cls, *, antecedent: SymbolicExpression, consequent: ConditionType
    ) -> Implies:
        """
        :param antecedent: The condition that implies the other one.
        :param consequent: The condition that holds wherever the antecedent does.
        :return: The implication.
        """
        return cls(left=Not(_child_=antecedent), right=consequent)

    @property
    def antecedent(self) -> SymbolicExpression:
        """
        The condition that implies the other one.
        """
        return self.left._child_

    @property
    def consequent(self) -> SymbolicExpression:
        """
        The condition that holds wherever the antecedent does.
        """
        return self.right


def chained_logic(
    operator: type[LogicalBinaryOperator], *conditions: ConditionType
) -> SymbolicExpression:
    """
    A chain of logic operation over multiple conditions, e.g. cond1 | cond2 | cond3.

    :param operator: The symbolic operator to apply between the conditions.
    :param conditions: The conditions to be chained.
    """
    prev_operation = None
    for condition in conditions:
        if prev_operation is None:
            prev_operation = condition
            continue
        prev_operation = operator(left=prev_operation, right=condition)
    if not isinstance(prev_operation, SymbolicExpression):
        prev_operation = Literal(_value_=True)
    return prev_operation


def flatten_operands(
    expr: SymbolicExpression, operator_type: type[BinaryExpression]
) -> list:
    """
    Recursively flatten a homogeneous binary chain into a flat operand list.

    ``flatten_operands(AND(left=AND(left=a, right=b), right=c), AND)`` yields ``[a, b,
    c]``.  A node that is not an instance of *operator_type* is returned as a single-
    element list.

    :param expr: Root of the expression tree to flatten.
    :param operator_type: The binary operator class whose chains to flatten (e.g.
        :class:`AND`, :class:`OR`).
    :return: Flat list of operand expressions.
    """
    if not isinstance(expr, operator_type):
        return [expr]
    return flatten_operands(expr.left, operator_type) + flatten_operands(
        expr.right, operator_type
    )
