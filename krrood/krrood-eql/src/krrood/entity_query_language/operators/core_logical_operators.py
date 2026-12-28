"""
This module defines the core logical operators for the Entity Query Language.

It contains implementations of basic logical operations like AND, OR, and NOT.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from typing_extensions import Iterable, TYPE_CHECKING

from krrood.entity_query_language.core.base_expressions import (
    TruthValuedExpression,
    TruthValueOperator,
    UnaryExpression,
    OperationResult,
    BinaryExpression,
    SymbolicExpression,
)
from krrood.entity_query_language.core.variable import Literal
from krrood.patterns.classproperty import classproperty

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

    def _build_result_from_operand_(
        self, *, truth: bool | None, operand_result: OperationResult
    ) -> OperationResult:
        """
        :param truth: The truth of this operator; none if it is undecided.
        :param operand_result: The result of the operand it follows from.
        :return: The result of this operator with that truth.
        """
        if truth is None:
            return self._build_undecided_result_(operand_result=operand_result)
        return self._build_operation_result_with_truth_(
            truth=truth, bindings=operand_result.bindings, child_result=operand_result
        )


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
            child=self._child_, sources=sources, includes_undecided=True
        ):
            # Include child_result as previous so the satisfaction-tracking chain extends
            # through the negated child's evaluation, keeping ancestor conditions
            # reachable in the result chain.
            yield self._build_result_from_operand_(
                truth=child_result.is_false if child_result.is_decided else None,
                operand_result=child_result,
            )


@dataclass(kw_only=True, eq=False, repr=False)
class LogicalBinaryOperator(LogicalOperator, BinaryExpression, ABC):
    """
    Abstract base class for logical operators that take two operands (i.e. have two
    children) only.
    """


@dataclass(kw_only=True, eq=False, repr=False)
class Connective(LogicalBinaryOperator, ABC):
    """
    A binary operator whose truth follows from the truth of its operands, whatever their
    order: :class:`AND` and :class:`OR`.

    The right operand is evaluated only where the left one does not settle the truth
    already: where it is not false for :class:`AND`, and not true for :class:`OR`.
    """

    @classproperty
    @abstractmethod
    def deciding_truth(cls) -> bool:
        """
        The truth value that settles the operator as soon as one operand has it, whatever
        the other operand is: false for ``and_(a, b)``, which is false if ``a`` or ``b``
        is, and true for ``or_(a, b)``, which is true if ``a`` or ``b`` is.
        """

    @property
    def _distinguishes_false_from_undecided_(self) -> bool:
        """
        Overrides :attr:`TruthValueOperator._distinguishes_false_from_undecided_`: does
        so if the operator it is an operand of does.
        """
        return (
            isinstance(self._parent_, TruthValueOperator)
            and self._parent_._distinguishes_false_from_undecided_
        )

    def _evaluate__(
        self,
        *,
        sources: OperationResult,
    ) -> Iterable[OperationResult]:
        yielded = False
        for left_value in self._evaluate_child_as_condition_(
            child=self.left, sources=sources, includes_undecided=True
        ):
            yielded = True
            if self._needs_right_operand_(left_truth=left_value.truth):
                yield from self.evaluate_right(sources=left_value)
                continue
            yield self._build_result_from_operand_(
                truth=left_value.truth, operand_result=left_value
            )
        if not yielded:
            # Negation as failure: no variable value satisfied the condition. So the whole condition is False.
            yield self._build_operation_result_with_truth_(
                truth=False, bindings=sources.bindings, child_result=sources
            )

    def _needs_right_operand_(self, *, left_truth: bool | None) -> bool:
        """
        :param left_truth: The truth of the left operand; none if it is undecided.
        :return: Whether the right operand can still change the results of the query.
        """
        if left_truth is None:
            return self.deciding_truth or self._distinguishes_false_from_undecided_
        return left_truth != self.deciding_truth

    def evaluate_right(self, *, sources: OperationResult) -> Iterable[OperationResult]:
        """
        Evaluate the right operand where the left one does not settle the truth.

        :param sources: The result of the left operand.
        :return: The results of the operator.
        """
        for right_value in self._evaluate_child_as_condition_(
            child=self.right, sources=sources, includes_undecided=True
        ):
            is_settled = sources.is_decided or right_value.truth == self.deciding_truth
            yield self._build_result_from_operand_(
                truth=right_value.truth if is_settled else None,
                operand_result=right_value,
            )


@dataclass(kw_only=True, eq=False, repr=False)
class AND(Connective):
    """
    A symbolic AND operation that can be used to combine multiple symbolic expressions.

    One false operand makes it false, so the right operand is evaluated only where the
    left one is not false.
    """

    @classproperty
    def deciding_truth(cls) -> bool:
        return False


@dataclass(kw_only=True, eq=False, repr=False)
class OR(Connective):
    """
    A logical OR operator that evaluates the right operand only where the left operand
    does not hold.

    It is like an 'ElseIf`.
    """

    @classproperty
    def deciding_truth(cls) -> bool:
        return True

    def _state_fields_to_generate_(
        self, *, generation: UnstatedFieldGeneration
    ) -> None:
        """
        Unlike :meth:`HasExpression._state_fields_to_generate_`, every alternative
        states its fields.
        """
        self.left._state_fields_to_generate_(generation=generation)
        self.right._state_fields_to_generate_(generation=generation)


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
