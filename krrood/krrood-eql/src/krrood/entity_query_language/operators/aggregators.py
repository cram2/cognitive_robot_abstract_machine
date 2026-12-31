"""
This module defines aggregator functions for the Entity Query Language.

It contains classes for counting, summing, averaging, and finding
extreme values in query results.
"""

from __future__ import annotations

import numbers
import statistics
import uuid
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field

from typing_extensions import (
    Iterator,
    Iterable,
    Callable,
    Any,
    Collection,
    TYPE_CHECKING,
)

from krrood.entity_query_language.core.base_expressions import (
    UnaryExpression,
    Bindings,
    OperationResult,
    Selectable,
)
from krrood.entity_query_language.exceptions import (
    NestedAggregationError,
    InvalidChildType,
)
from krrood.entity_query_language.utils import T
from krrood.entity_query_language.core.mapped_variable import CanBehaveLikeAVariable

if TYPE_CHECKING:
    from krrood.entity_query_language.query.query import Entity
    from krrood.entity_query_language.query.operations import GroupedBy
    from krrood.entity_query_language.backends import QueryBackend
    from krrood.entity_query_language.ground_term import TermReader


IntOrFloat = int | float
"""
A type representing a number, which can be either an integer or a float.
"""


@dataclass(kw_only=True, eq=False, repr=False)
class Aggregator(UnaryExpression, CanBehaveLikeAVariable[T], ABC):
    """
    Base class for aggregators.

    Aggregators are unary selectable expressions that take a single
    expression as a child. They aggregate the results of the child
    expression and evaluate to either a single value or a set of
    aggregated  values for each group when `grouped_by()` is used.
    """

    _distinct_: bool = field(kw_only=True, default=False)
    """
    Whether to consider only distinct values from the child results when
    applying the aggregation function.
    """

    def __post_init__(self):
        if isinstance(self._child_, Aggregator):
            raise NestedAggregationError(parent_aggregator=self)
        super().__post_init__()
        self._var_ = self

    def evaluate(
        self, *, backend: QueryBackend | None = None, state: TermReader | None = None
    ) -> Iterator[T]:
        """
        Wrap the aggregator in an entity and evaluate it (i.e., make a query
        with this aggregator as the selected expression and evaluate it.).

        :param backend: The query backend to evaluate with; forwarded to
            the wrapping entity.
        :param state: Forwarded to the wrapping entity.
        :return: An iterator over the aggregator results.
        """
        from krrood.entity_query_language.query.query import Entity

        return Entity(_selected_variables_=(self,)).evaluate(
            backend=backend, state=state
        )

    def grouped_by(self, *variables: Selectable) -> Entity:
        """
        Group the results by the given variables.
        """
        from krrood.entity_query_language.query.query import Entity

        return Entity(_selected_variables_=(self,)).grouped_by(*variables)

    def _evaluate__(
        self,
        *,
        sources: OperationResult,
    ) -> Iterator[OperationResult]:
        yield from (
            OperationResult(
                bindings=sources.bindings | aggregation_result,
                operand=self,
                previous_operation_result=child_result,
            )
            for child_result in self._child_._evaluate_(sources=sources)
            if child_result.is_decided
            for aggregation_result in self._apply_aggregation_function_and_get_bindings_(
                child_result=child_result
            )
        )

    @abstractmethod
    def _apply_aggregation_function_and_get_bindings_(
        self, *, child_result: OperationResult
    ) -> Iterator[Bindings]:
        """
        Apply the aggregation function to the results of the child.

        :param child_result: The result of the child.
        :return: Bindings containing the aggregated result.
        """
        ...

    @property
    def _source_root_(self) -> Any | None:
        """
        :return: The root :class:`~krrood.entity_query_language.core.variable.Variable`
            this aggregator aggregates over (e.g. the ``BankTransaction`` behind
            ``max(t.amount_details.amount)``), or ``None`` when the child is not rooted
            in a variable.
        """
        from krrood.entity_query_language.core.mapped_variable import MappedVariable
        from krrood.entity_query_language.core.variable import Variable

        child = self._child_
        root = child._chain_root_ if isinstance(child, MappedVariable) else child
        return root if isinstance(root, Variable) else None

    @property
    def _leaf_attribute_(self) -> Any | None:
        """
        :return: The leaf :class:`~krrood.entity_query_language.core.mapped_variable.Attribute`
            of this aggregator's child chain (e.g. the ``amount`` node behind
            ``max(t.amount_details.amount)``), or ``None`` when the child is not an
            attribute chain.
        """
        from krrood.entity_query_language.core.mapped_variable import (
            Attribute,
            MappedVariable,
        )

        child = self._child_
        if not isinstance(child, MappedVariable):
            return None
        path = child._access_path_
        if path and isinstance(path[-1], Attribute):
            return path[-1]
        return None


@dataclass(kw_only=True, eq=False, repr=False)
class Count(Aggregator[T]):
    """
    Count the number of child results.
    """

    def _apply_aggregation_function_and_get_bindings_(
        self, *, child_result: OperationResult
    ) -> Iterator[Bindings]:
        if self._distinct_:
            yield {self._id_: len(set(child_result.value))}
        else:
            yield {self._id_: len(child_result.value)}


@dataclass(kw_only=True, eq=False, repr=False)
class CountAll(Count[T]):
    """
    Count all results per group.

    Unlike :class:`Count`, this aggregator has no child expression. The per-group row count is
    computed and injected by the enclosing
    :class:`~krrood.entity_query_language.query.operations.GroupedBy` under this aggregator's
    identifier, and this node merely surfaces that already-bound value. Because building a query
    never has to wire a child onto it, a shared ``count_all`` can be embedded in several queries
    without one corrupting another.
    """

    _child_: GroupedBy | None = field(init=False, default=None)
    """
    Always ``None``; the count of all rows per group is supplied by the grouping rather than by
    aggregating a child expression.
    """

    def _evaluate__(self, *, sources: OperationResult) -> Iterator[OperationResult]:
        """
        Surface the per-group row count that the grouping already bound to this aggregator's
        identifier.
        """
        yield OperationResult(bindings=sources.bindings, operand=self)


@dataclass(kw_only=True, eq=False, repr=False)
class CountRange(Count[T]):
    """
    Count concrete matches and return an ``int`` when there is no uncertainty,
    or a closed ``SimpleInterval`` when ``...`` (Ellipsis) values exist in the
    variable's domain.

    If the domain contains no Ellipsis values a plain ``int`` is
    returned.
    """

    _original_child_: Selectable[T] | None = field(init=False, default=None)

    def __post_init__(self):
        self._original_child_ = self._child_
        super().__post_init__()

    def _apply_aggregation_function_and_get_bindings_(
        self, *, child_result: OperationResult
    ) -> Iterator[Bindings]:
        """
        Count concrete matches and yield an ``int`` when the count is certain,
        or a closed ``SimpleInterval`` when ellipsis values introduce
        uncertainty.

        :param child_result: The result from the child expression.
        :return: Bindings containing the count or the uncertainty
            interval.
        """
        values = child_result.value
        ellipsis_in_result = sum(1 for value in values if value is ...)
        concrete_count = len(values) - ellipsis_in_result
        ellipsis_count = ellipsis_in_result or self._count_ellipsis_in_domain_()

        if ellipsis_count == 0:
            yield {self._id_: concrete_count}
        else:
            # This import is added here to prevent global dependency on random-events which
            # is not installable currently on Windows, and is only needed here. Until the Windows problem is Solved
            # it is recommended to leave this here.
            from krrood.random_events.interval import SimpleInterval, Bound

            yield {
                self._id_: SimpleInterval.from_data(
                    lower=concrete_count,
                    upper=concrete_count + ellipsis_count,
                    left=Bound.CLOSED,
                    right=Bound.CLOSED,
                )
            }

    def _count_ellipsis_in_domain_(self) -> int:
        """
        Count the number of ellipsis values in the original child expression's
        domain.

        :return: The number of ellipsis values in the domain, or zero if
            there is no child.
        """
        if self._original_child_ is None:
            return 0
        return sum(
            1
            for result in self._original_child_._evaluate_(sources=None)
            if result.is_decided and result.value is ...
        )


@dataclass(kw_only=True, eq=False, repr=False)
class EntityAggregator(Aggregator[T], ABC):
    """
    Entity aggregators are aggregators where the child (the entity to be
    aggregated) is a selectable expression.

    Also, If given, make use of the key function to extract the value to
    be aggregated from the child result.
    """

    _child_: Selectable[T]
    """
    The child entity to be aggregated.
    """

    _default_value_: T | None = field(kw_only=True, default=None)
    """
    The default value to be returned if the child results are empty.
    """

    _key_function_: Callable[[Any], Any] | None = field(kw_only=True, default=None)
    """
    An optional function that extracts the value to be used in the aggregation.
    """

    def __post_init__(self):
        if not isinstance(self._child_, Selectable):
            raise InvalidChildType(
                invalid_child_type=type(self._child_), correct_child_types=[Selectable]
            )
        self._var_ = self
        super().__post_init__()

    def get_aggregation_result_from_child_result(
        self, *, result: OperationResult
    ) -> Iterator:
        """
        :param result: The current operation result from the child.
        :return: The aggregated result or the default value if the child result is empty.
        """
        if not result.has_value or len(result.value) == 0:
            yield self._default_value_
            return
        results = result.value
        if self._distinct_:
            results = set(results)
        yield from self.aggregation_function(result=results)

    @abstractmethod
    def aggregation_function(self, *, result: Collection) -> Iterator:
        """
        :param result: The child result to be aggregated.
        :return: The aggregated result.
        """
        ...


@dataclass(kw_only=True, eq=False, repr=False)
class Sum(EntityAggregator[numbers.Number]):
    """
    Calculate the sum of the child results.
    """

    def _apply_aggregation_function_and_get_bindings_(
        self, *, child_result: OperationResult
    ) -> Iterator[dict[uuid.UUID, IntOrFloat | None]]:
        for aggregation_result in self.get_aggregation_result_from_child_result(
            result=child_result
        ):
            yield {self._id_: aggregation_result}

    def aggregation_function(
        self, *, result: Collection[IntOrFloat]
    ) -> Iterator[IntOrFloat]:
        yield sum(result)


@dataclass(kw_only=True, eq=False, repr=False)
class Average(Sum):
    """
    Calculate the average of the child results.
    """

    def aggregation_function(
        self, *, result: Collection[IntOrFloat]
    ) -> Iterator[IntOrFloat]:
        for sum_value in super().aggregation_function(result=result):
            yield sum_value / len(result)


@dataclass(kw_only=True, eq=False, repr=False)
class Extreme(EntityAggregator[T], ABC):
    """
    Find and return the extreme value among the child results.

    If given, make use of the key function to extract the value to be
    compared.
    """

    def _apply_aggregation_function_and_get_bindings_(
        self, *, child_result: OperationResult
    ) -> Iterator[Bindings]:
        for extreme_val in self.get_aggregation_result_from_child_result(
            result=child_result
        ):
            bindings = child_result.bindings.copy()
            bindings[self._id_] = extreme_val
            yield bindings


@dataclass(kw_only=True, eq=False, repr=False)
class Max(Extreme[T]):
    """
    Find and return the maximum value among the child results.

    If given, make use of the key function to extract the value to be
    compared.
    """

    def aggregation_function(self, *, result: Iterable) -> Iterator[T]:
        yield max(result, key=self._key_function_)


@dataclass(kw_only=True, eq=False, repr=False)
class Min(Extreme[T]):
    """
    Find and return the minimum value among the child results.

    If given, make use of the key function to extract the value to be
    compared.
    """

    def aggregation_function(self, *, result: Iterable) -> Iterator[T]:
        yield min(result, key=self._key_function_)


@dataclass(kw_only=True, eq=False, repr=False)
class MultiMode(Extreme[T]):
    """
    Find and return all the equivalent mode values among the child results.

    Similar to `statistics.multimode`, see
    its documentation for more details: https://docs.python.org/3/library/statistics.html#statistics.multimode.
    """

    def aggregation_function(self, *, result: Iterable) -> Iterator[T]:
        counter = Counter(result)
        max_count = max(counter.values())
        yield from (k for k, v in counter.items() if v == max_count)


@dataclass(kw_only=True, eq=False, repr=False)
class Mode(Extreme[T]):
    """
    Find and return the mode value among the child results.

    Same as {py:class}`MultiMode`, but only returns the first mode value
    found.
    """

    def aggregation_function(self, *, result: Iterable) -> Iterator[T]:
        yield statistics.mode(result)
