"""
Logical quantifiers for the Entity Query Language.

This module provides quantified conditionals such as universal (ForAll) and existential
(Exists) operators that evaluate conditions over the values of a variable.
"""

from __future__ import annotations

import uuid
import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import cached_property

from typing_extensions import Iterable, Iterator

from krrood.entity_query_language.core.base_expressions import (
    Operand,
    OperationResult,
    Selectable,
    SymbolicExpression,
)
from krrood.entity_query_language.evaluation_context import get_evaluation_context
from krrood.entity_query_language.operators.core_logical_operators import (
    LogicalBinaryOperator,
)
from krrood.entity_query_language.query.query import Query
from krrood.entity_query_language.utils import (
    cartesian_product_while_passing_the_bindings_around,
)


# %% occurrences in a quantifier's enclosing query


@dataclass(kw_only=True, frozen=True)
class ExpressionOccurrence:
    """
    One place an expression occurs in the enclosing query of a quantifier, as that query
    is walked to find the quantifier's outer-visible variables.
    """

    expression: SymbolicExpression
    """
    The expression that occurs.
    """

    is_inside_quantifier: bool
    """
    Whether the occurrence is inside the quantifier whose outer-visible variables are
    being found.
    """

    variables_of_enclosing_quantifiers: tuple[SymbolicExpression, ...] = ()
    """
    The variables of the other quantifiers this occurrence is nested in.
    """

    @property
    def key(self) -> tuple[uuid.UUID, bool, tuple[uuid.UUID, ...]]:
        """
        What tells this occurrence apart from the other occurrences of its expression.
        """
        return (
            self.expression._id_,
            self.is_inside_quantifier,
            tuple(
                variable._id_ for variable in self.variables_of_enclosing_quantifiers
            ),
        )

    def depends_on_an_enclosing_quantifier(self) -> bool:
        """
        :return: Whether the expression contains the variable of another quantifier it
            is nested in, which binds that variable itself.
        """
        return any(
            self.expression._contains_(expression=variable)
            for variable in self.variables_of_enclosing_quantifiers
        )

    def occurrence_of(
        self, *, expression: SymbolicExpression, is_inside_quantifier: bool
    ) -> ExpressionOccurrence:
        """
        :param expression: An expression nested directly in this occurrence.
        :param is_inside_quantifier: Whether it is inside the quantifier being looked
            at.
        :return: The occurrence of *expression* there.
        """
        variables = self.variables_of_enclosing_quantifiers
        if isinstance(self.expression, QuantifiedConditional):
            variables = (*variables, self.expression.variable)
        return ExpressionOccurrence(
            expression=expression,
            is_inside_quantifier=is_inside_quantifier,
            variables_of_enclosing_quantifiers=variables,
        )

    def child_occurrences(self) -> list[ExpressionOccurrence]:
        """
        :return: The occurrences of the children of the expression, in order. A nested
            query is a scope of its own, so it has none.
        """
        if isinstance(self.expression, Query):
            return []
        return [
            self.occurrence_of(
                expression=child, is_inside_quantifier=self.is_inside_quantifier
            )
            for child in self.expression._children_
        ]


# %% quantifiers


@dataclass(kw_only=True, eq=False, repr=False)
class QuantifiedConditional(LogicalBinaryOperator, ABC):
    """
    This is the super class of the universal, and existential conditional operators.

    It is a binary logical operator that has a quantified variable and a condition on
    the values of that variable.

    A variable of the quantifier that also occurs elsewhere in the enclosing query,
    whether selected or used by another condition, is outer-visible: the quantifier is
    evaluated once per binding of the outer-visible variables. A variable that occurs
    only inside the quantifier, including inside the quantified variable's own domain
    expression, is local to it and is quantified together with the quantified variable.
    """

    def __post_init__(self):
        """
        Read the quantified operand as the variable and condition it quantifies with
        (see :meth:`~krrood.entity_query_language.core.base_expressions.Operand._quantif
        ier_operands_`).
        """
        if isinstance(self.left, Operand):
            self.left, self.right = self.left._quantifier_operands_(
                condition=self.right
            )
        super().__post_init__()

    @property
    def variable(self):
        return self.left

    @property
    def condition(self):
        return self.right

    def _evaluate__(
        self,
        *,
        sources: OperationResult,
    ) -> Iterable[OperationResult]:
        """
        Evaluate the quantifier once per binding of its outer-visible variables.

        :param sources: The current bindings.
        :return: The results of the quantifier for every outer binding, and an undecided
            one wherever an outer-visible variable has no value.
        """
        outer_visible_variables = self._outer_visible_variables_()
        if not outer_visible_variables:
            yield from self._evaluate_for_outer_binding_(sources=sources)
            return
        for outer_result in cartesian_product_while_passing_the_bindings_around(
            outer_visible_variables, sources
        ):
            if not outer_result.is_decided:
                yield self._build_undecided_result_(operand_result=outer_result)
                continue
            yield from self._evaluate_for_outer_binding_(sources=outer_result)

    @abstractmethod
    def _evaluate_for_outer_binding_(
        self, *, sources: OperationResult
    ) -> Iterable[OperationResult]:
        """
        Evaluate the quantifier under one binding of its outer-visible variables.

        :param sources: The bindings, with every outer-visible variable bound.
        :return: The results of the quantifier under these bindings.
        """

    def _outer_visible_variables_(self) -> tuple[Selectable, ...]:
        """
        :return: The outer-visible variables of this quantifier in the query being
            evaluated. The quantified variable is one of them when it also occurs
            elsewhere.
        """
        evaluation_context = get_evaluation_context()
        if evaluation_context is None:
            return self._compute_outer_visible_variables_()
        cache = evaluation_context.outer_visible_variables_cache
        if self._id_ not in cache:
            cache[self._id_] = tuple(
                weakref.ref(variable)
                for variable in self._compute_outer_visible_variables_()
            )
        return tuple(reference() for reference in cache[self._id_])

    def _compute_outer_visible_variables_(self) -> tuple[Selectable, ...]:
        """
        :return: The variables of this quantifier that also occur in its enclosing
            query outside this quantifier.
        """
        scope = self._enclosing_query_()
        if scope is None:
            return ()
        inside_this_quantifier: dict[uuid.UUID, SymbolicExpression] = {}
        ids_outside_this_quantifier = set()
        for occurrence in self._occurrences_in_(scope=scope):
            expression = occurrence.expression
            if occurrence.is_inside_quantifier:
                inside_this_quantifier.setdefault(expression._id_, expression)
            elif not occurrence.depends_on_an_enclosing_quantifier():
                ids_outside_this_quantifier.add(expression._id_)
        return tuple(
            expression
            for expression_id, expression in inside_this_quantifier.items()
            if isinstance(expression, Selectable)
            and expression_id in ids_outside_this_quantifier
        )

    def _occurrences_in_(self, *, scope: Query) -> Iterator[ExpressionOccurrence]:
        """
        :param scope: The query enclosing this quantifier.
        :return: Every occurrence of an expression in *scope*, depth first, apart from
            this quantifier itself, whose condition and variable are inside it.
        """
        visited_keys = set()
        stack = [
            ExpressionOccurrence(expression=child, is_inside_quantifier=False)
            for child in reversed(scope._children_)
        ]
        while stack:
            occurrence = stack.pop()
            if occurrence.key in visited_keys:
                continue
            visited_keys.add(occurrence.key)
            if occurrence.expression._id_ == self._id_:
                stack.extend(
                    ExpressionOccurrence(
                        expression=expression,
                        is_inside_quantifier=True,
                        variables_of_enclosing_quantifiers=occurrence.variables_of_enclosing_quantifiers,
                    )
                    for expression in (self.condition, self.variable)
                )
                continue
            yield occurrence
            stack.extend(reversed(occurrence.child_occurrences()))

    def _enclosing_query_(self) -> Query | None:
        """
        :return: The innermost query containing this quantifier within the query being
            evaluated, or within this quantifier's tree outside an evaluation. None when
            this quantifier is not inside a query.
        """
        root = self._evaluation_root_query_
        visited_ids = set()
        stack = [(root, root if isinstance(root, Query) else None)]
        while stack:
            expression, scope = stack.pop()
            if expression._id_ == self._id_:
                return scope
            if expression._id_ in visited_ids:
                continue
            visited_ids.add(expression._id_)
            if isinstance(expression, Query):
                scope = expression
            stack.extend((child, scope) for child in reversed(expression._children_))
        return None


@dataclass(kw_only=True, eq=False, repr=False)
class ForAll(QuantifiedConditional):
    """
    This operator is the universal conditional operator.

    It returns bindings that satisfy the condition for all the values of the quantified
    variable. It is efficient as it ignores the bindings that don't satisfy the
    condition.
    """

    @cached_property
    def condition_unique_variable_ids(self) -> list[uuid.UUID]:
        return [
            v._id_
            for v in self.condition._unique_variables_.difference(
                self.left._unique_variables_
            )
        ]

    def _evaluate_for_outer_binding_(
        self,
        *,
        sources: OperationResult,
    ) -> Iterable[OperationResult]:
        solution_set = None

        for variable_result in self.variable._evaluate_(sources=sources):
            if not variable_result.is_decided:
                continue
            if solution_set is None:
                solution_set = self.get_all_candidate_solutions(
                    variable_result=variable_result
                )
            else:
                solution_set = [
                    solution
                    for solution in solution_set
                    if self.evaluate_condition(
                        sources=OperationResult(
                            bindings={**solution, **variable_result.bindings}
                        )
                    )
                ]
            if not solution_set:
                solution_set = []
                break

        if solution_set is None:
            # The variable has no values: the condition holds for all of them vacuously.
            yield self._build_operation_result_with_truth_(
                truth=True, bindings=sources.bindings
            )
            return
        if not solution_set:
            # Negation as failure: the condition fails for some value of the variable.
            yield self._build_operation_result_with_truth_(
                truth=False, bindings=sources.bindings
            )
            return
        # Yield the remaining bindings (non-universal) merged with the incoming sources
        yield from [
            self._build_operation_result_with_truth_(
                truth=True, bindings=sources.bindings | solution
            )
            for solution in solution_set
        ]

    def get_all_candidate_solutions(self, *, variable_result: OperationResult):
        values_that_satisfy_condition = []
        # Evaluate the condition under this particular universal value
        for condition_result in self._evaluate_child_as_condition_(
            child=self.condition, sources=variable_result
        ):
            if condition_result.is_false:
                continue
            condition_bindings = {
                k: v
                for k, v in condition_result.bindings.items()
                if k in self.condition_unique_variable_ids
            }
            values_that_satisfy_condition.append(condition_bindings)
        return values_that_satisfy_condition

    def evaluate_condition(self, *, sources: OperationResult) -> bool:
        """
        :param sources: The bindings, with the quantified variable bound.
        :return: Whether the first decided result of the condition is true; ``False`` if
            the condition has none.
        """
        for condition_result in self._evaluate_child_as_condition_(
            child=self.condition, sources=sources
        ):
            if condition_result.is_decided:
                return condition_result.is_true
        return False

    def _invert_(self):
        return Exists(left=self.variable, right=self.condition._invert_())


@dataclass(kw_only=True, eq=False, repr=False)
class Exists(QuantifiedConditional):
    """
    An existential checker that checks if a condition holds for any value of the
    variable given, the benefit of this is that it returns True if the condition holds
    for any value without getting all the condition values that hold for one specific
    value of the variable.
    """

    def _evaluate_for_outer_binding_(
        self,
        *,
        sources: OperationResult,
    ) -> Iterable[OperationResult]:
        for variable_result in self._evaluate_child_as_condition_(
            child=self.variable, sources=sources
        ):
            if self.variable._id_ not in variable_result.bindings:
                continue
            variable_result = variable_result.update(other=sources.bindings)
            if not self._condition_holds_for_(variable_result=variable_result):
                continue
            # The witness is local to the quantifier; it does not appear in the results.
            yield self._build_operation_result_with_truth_(
                truth=True, bindings=sources.bindings, child_result=variable_result
            )
            return

        # Negation as failure: no variable value satisfied the condition.
        yield self._build_operation_result_with_truth_(
            truth=False, bindings=sources.bindings
        )

    def _condition_holds_for_(self, *, variable_result: OperationResult) -> bool:
        """
        :param variable_result: A binding for this quantifier's variable.
        :return: Whether the condition is true for any evaluation under *variable_result*.
        """
        return any(
            condition_result.is_true
            for condition_result in self._evaluate_child_as_condition_(
                child=self.condition, sources=variable_result
            )
        )


# %% distinct elements of a collection


@dataclass(kw_only=True)
class QuantifiedElement:
    """
    One element that :class:`ExistsDistinctElements` looks for in its collection.
    """

    variable: Selectable
    """
    The variable ranging over the elements of the collection.
    """

    condition: SymbolicExpression | None
    """
    The condition the element satisfies; ``None`` for an element any element of the
    collection stands for.
    """


@dataclass(kw_only=True)
class DistinctElementAssignment:
    """
    The search for an assignment of distinct elements of a collection to the elements
    looked for, each to one that satisfies its condition, as a bipartite matching found
    by augmenting paths.
    """

    candidate_positions: list[set[int]]
    """
    For every element looked for, the positions in the collection of the elements that
    satisfy its condition.
    """

    looked_for_by_position: dict[int, int] = field(default_factory=dict)
    """
    The element looked for that each assigned position is assigned to, by position.
    """

    def exists(self) -> bool:
        """
        :return: Whether every element looked for can be assigned a distinct position.
        """
        return all(
            self._assign_(looked_for=looked_for, visited_positions=set())
            for looked_for in range(len(self.candidate_positions))
        )

    def _assign_(self, *, looked_for: int, visited_positions: set[int]) -> bool:
        """
        Assign the element looked for a position, moving elements assigned before to
        other positions where that frees one.

        :param looked_for: The index of the element looked for.
        :param visited_positions: The positions tried on this augmenting path.
        :return: Whether a position was assigned.
        """
        for position in self.candidate_positions[looked_for]:
            if position in visited_positions:
                continue
            visited_positions.add(position)
            holder = self.looked_for_by_position.get(position)
            if holder is None or self._assign_(
                looked_for=holder, visited_positions=visited_positions
            ):
                self.looked_for_by_position[position] = looked_for
                return True
        return False


@dataclass(kw_only=True, eq=False, repr=False)
class ExistsDistinctElements(QuantifiedConditional):
    """
    Holds if distinct elements of a collection satisfy, one each, the conditions of the
    elements looked for.

    The quantified variable is the collection, and the condition is the conjunction of
    the elements' conditions.
    """

    elements: list[QuantifiedElement]
    """
    The elements looked for, each with a variable over the collection of its own.
    """

    def _evaluate_for_outer_binding_(
        self, *, sources: OperationResult
    ) -> Iterable[OperationResult]:
        assignment = DistinctElementAssignment(
            candidate_positions=[
                self._satisfying_positions_(element=element, sources=sources)
                for element in self.elements
            ]
        )
        # The witnesses are local to the quantifier; they do not appear in the results.
        yield self._build_operation_result_with_truth_(
            truth=assignment.exists(), bindings=sources.bindings
        )

    def _satisfying_positions_(
        self, *, element: QuantifiedElement, sources: OperationResult
    ) -> set[int]:
        """
        :param element: An element looked for.
        :param sources: The bindings, with every outer-visible variable bound.
        :return: The positions in the collection of the elements that satisfy its
            condition.
        """
        positions = set()
        for position, element_result in enumerate(
            self._evaluate_child_as_condition_(child=element.variable, sources=sources)
        ):
            if element.variable._id_ not in element_result.bindings:
                continue
            if element.condition is None or any(
                condition_result.is_true
                for condition_result in self._evaluate_child_as_condition_(
                    child=element.condition,
                    sources=element_result.update(other=sources.bindings),
                )
            ):
                positions.add(position)
        return positions
