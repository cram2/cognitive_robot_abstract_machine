"""
This module defines the core logical operators for the Entity Query Language.

It contains implementations of basic logical operations like AND, OR, and NOT.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from typing_extensions import Iterable, Iterator, TYPE_CHECKING

from krrood.entity_query_language.core.base_expressions import (
    TruthValuedExpression,
    TruthValueOperator,
    UnaryExpression,
    OperationResult,
    BinaryExpression,
    SymbolicExpression,
)
from krrood.entity_query_language.core.variable import Literal
from krrood.entity_query_language.evaluation_context import (
    MissingParts,
    get_evaluation_context,
)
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

    def _evaluate_(
        self, *, sources: OperationResult | None = None
    ) -> Iterator[OperationResult]:
        """
        Overrides :meth:`SymbolicExpression._evaluate_`: leaves out the undecided
        results, which only the logical operators combine.
        """
        yield from (
            result
            for result in super()._evaluate_(sources=sources)
            if not result.is_undecided
        )

    def _evaluate_operand_(
        self, *, operand: SymbolicExpression, sources: OperationResult
    ) -> Iterator[OperationResult]:
        """
        Evaluate an operand as a condition, with an undecided result for every object
        that lacks a part the operand is about.

        :param operand: The operand to evaluate.
        :param sources: The current bindings.
        :return: The true, false and undecided results of the operand.
        """
        evaluation_context = get_evaluation_context()
        if evaluation_context is None:
            yield from self._evaluate_child_as_condition_(
                child=operand, sources=sources
            )
            return
        if isinstance(operand, LogicalOperator):
            evaluation_context.truth_value_operator_children.record(
                expression_id=operand._id_
            )
            for result in operand._evaluate_within_(
                evaluation_context=evaluation_context, sources=sources
            ):
                yield result._as_fresh_observation_() if result.has_value else result
            return
        missing_parts = MissingParts(condition=operand)
        for result in evaluation_context.iterate_collecting_missing_parts(
            missing_parts=missing_parts,
            results=self._evaluate_child_as_condition_(child=operand, sources=sources),
        ):
            if missing_parts.owner_results:
                yield from self._undecided_results_(missing_parts=missing_parts)
            yield result
        yield from self._undecided_results_(missing_parts=missing_parts)

    @staticmethod
    def _undecided_results_(*, missing_parts: MissingParts) -> list[OperationResult]:
        """
        :param missing_parts: The objects found to lack a part, which are taken out.
        :return: An undecided result for each of them.
        """
        return [
            OperationResult(
                bindings=owner_result.bindings,
                operand=missing_parts.condition,
                previous_operation_result=owner_result,
                is_undecided=True,
            )
            for owner_result in missing_parts.take_owner_results()
        ]

    def _build_undecided_result_(
        self, *, child_result: OperationResult
    ) -> OperationResult:
        """
        :param child_result: The result this one is derived from.
        :return: A result of this operator that is neither true nor false.
        """
        return OperationResult(
            bindings=child_result.bindings,
            operand=self,
            previous_operation_result=child_result,
            is_undecided=True,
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

        for child_result in self._evaluate_operand_(
            operand=self._child_, sources=sources
        ):
            if child_result.is_undecided:
                yield self._build_undecided_result_(child_result=child_result)
                continue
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


@dataclass(kw_only=True, eq=False, repr=False)
class Connective(LogicalBinaryOperator, ABC):
    """
    A binary operator whose truth follows from the truth of its operands, whatever their
    order: one operand with the :attr:`deciding_truth` gives it that truth.

    The right operand is evaluated only where the left one does not decide.
    """

    @classproperty
    @abstractmethod
    def deciding_truth(cls) -> bool:
        """
        :return: The truth value that decides the operator if one operand has it.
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
        deciding_truth = self.deciding_truth
        for left_value in self._evaluate_operand_(operand=self.left, sources=sources):
            yielded = True
            if not left_value.is_undecided and left_value.is_true == deciding_truth:
                yield self._build_operation_result_with_truth_(
                    truth=deciding_truth,
                    bindings=left_value.bindings,
                    child_result=left_value,
                )
                continue
            if left_value.is_undecided and not self.can_right_operand_matter:
                yield self._build_undecided_result_(child_result=left_value)
                continue
            yield from self.evaluate_right(sources=left_value)
        if not yielded:
            # Negation as failure: no variable value satisfied the condition. So the whole condition is False.
            yield self._build_operation_result_with_truth_(
                truth=False, bindings=sources.bindings, child_result=sources
            )

    @property
    def can_right_operand_matter(self) -> bool:
        """
        Whether the right operand can change the results of the query where the left one
        is undecided.
        """
        return self.deciding_truth or self._distinguishes_false_from_undecided_

    def evaluate_right(self, *, sources: OperationResult) -> Iterable[OperationResult]:
        """
        Evaluate the right operand where the left one does not decide.

        :param sources: The result of the left operand.
        :return: The results of the operator.
        """
        for right_value in self._evaluate_operand_(operand=self.right, sources=sources):
            if right_value.is_undecided or (
                sources.is_undecided and right_value.is_true != self.deciding_truth
            ):
                yield self._build_undecided_result_(child_result=right_value)
                continue
            yield self._build_operation_result_with_truth_(
                truth=right_value.is_true,
                bindings=right_value.bindings,
                child_result=right_value,
            )


@dataclass(kw_only=True, eq=False, repr=False)
class AND(Connective):
    """
    A symbolic AND operation that can be used to combine multiple symbolic expressions.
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
