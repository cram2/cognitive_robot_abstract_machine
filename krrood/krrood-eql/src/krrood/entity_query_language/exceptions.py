"""
This module defines some custom exception types used by the entity_query_language
package.
"""

from __future__ import annotations

import uuid
from abc import ABC
from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING, Any, Callable

from krrood.exceptions import DataclassException

if TYPE_CHECKING:
    from krrood.entity_query_language.enums import ProbabilisticLibrary
    import krrood.random_events.variable
    from krrood.probabilistic_models.causal_structure.identification import (
        Identification,
    )

    from krrood.entity_query_language.backends import QueryBackend
    from krrood.entity_query_language.query.query import (
        Query,
    )
    from krrood.entity_query_language.query.operations import GroupedBy
    from krrood.entity_query_language.operators.aggregators import Aggregator
    from krrood.entity_query_language.query.builders import GroupedByBuilder
    from krrood.entity_query_language.core.base_expressions import (
        SymbolicExpression,
        Selectable,
    )
    from krrood.entity_query_language.core.mapped_variable import (
        Attribute,
        MappedVariable,
    )
    from krrood.entity_query_language.core.variable import Variable
    from krrood.entity_query_language.query.match import (
        Match,
        AbstractMatchExpression,
        AttributeMatch,
    )
    from krrood.parametrization.probabilistic_queries import (
        Probability,
        ProbabilisticQuery,
    )


@dataclass(kw_only=True)
class QuantificationNotSatisfiedError(DataclassException, ABC):
    """
    Represents a custom exception where the quantification constraints are not
    satisfied.

    This exception is used to indicate errors related to the quantification of the query
    results.

    For further details, see :doc:`/krrood/doc/eql/result_quantifiers`.
    """

    expression: SymbolicExpression
    """
    The query expression whose result count violated the quantification constraint.
    """
    expected_number: int
    """
    Expected number of solutions (i.e, quantification constraint value).
    """


@dataclass(kw_only=True)
class GreaterThanExpectedNumberOfSolutions(QuantificationNotSatisfiedError):
    """
    Represents an error when the number of solutions exceeds the expected threshold.

    For further details, see :doc:`/krrood/doc/eql/result_quantifiers`.
    """

    def error_message(self) -> str:
        return f"More than {self.expected_number} solutions found for the expression {self.expression}."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class LessThanExpectedNumberOfSolutions(QuantificationNotSatisfiedError):
    """
    Represents an error that occurs when the number of solutions found is lower than the
    expected number.

    For further details, see :doc:`/krrood/doc/eql/result_quantifiers`.
    """

    found_number: int
    """
    The number of solutions found.
    """

    def error_message(self) -> str:
        return (
            f"Found {self.found_number} solutions which is less than the expected {self.expected_number} "
            f"solutions for the expression {self.expression}."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class MultipleSolutionFound(GreaterThanExpectedNumberOfSolutions):
    """
    Raised when a query unexpectedly yields more than one solution where a single result
    was expected.

    For further details, see :doc:`/krrood/doc/eql/result_quantifiers`.
    """

    expected_number: int = 1


@dataclass(kw_only=True)
class NoSolutionFound(LessThanExpectedNumberOfSolutions):
    """
    Raised when a query does not yield any solution.

    For further details, see :doc:`/krrood/doc/eql/result_quantifiers`.
    """

    expected_number: int = 1
    found_number: int = 0


@dataclass(kw_only=True)
class LogicalError(DataclassException):
    """
    Raised when there is an error in the logical structure/evaluation of the query.
    """


@dataclass(kw_only=True)
class VariableCannotBeEvaluated(DataclassException):
    """
    Raised when a variable cannot be evaluated due to missing or invalid information in
    the variable.
    """

    variable: Variable

    def error_message(self) -> str:
        return (
            f"Variable {self.variable} cannot be evaluated because of missing or invalid information."
            f"The variable couldn't be identified as one of (already bound, has a domain, or is inferred,"
            f"Check that the variable is correctly defined and that all required information is provided."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class UsageError(DataclassException):
    """
    Raised when there is an incorrect usage of the entity query language API.
    """

    ...


@dataclass(kw_only=True)
class TryingToModifyAnAlreadyBuiltQuery(UsageError):
    """
    Raised when trying to build an already built `Query`.

    Check how to write queries correctly in
    :doc:`/krrood/doc/eql/writing_queries`.
    """

    query: Query
    """
    The query that has already been built.
    """

    def error_message(self) -> str:
        return f"{self.query} was already built."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class SymbolicDunderAccessError(AttributeError, UsageError):
    """
    Raised when a dunder attribute is accessed symbolically on a query variable.

    Subclasses :class:`AttributeError` so that ``copy``/``pickle`` and other machinery
    that probes optional dunder hooks via ``getattr(obj, "__hook__", default)`` still
    treats the access as a missing attribute instead of propagating an error.
    """

    attribute_name: str
    """
    The dunder attribute name that was accessed symbolically.
    """

    def error_message(self) -> str:
        return (
            f"The dunder attribute {self.attribute_name!r} cannot be accessed symbolically on a "
            f"query variable. Dunder (double-underscore) names are never treated as symbolic "
            f"attribute access: mapping them would let copy/pickle machinery recurse into endless "
            f"variable creation and blur the language semantics."
        )

    def suggest_correction(self) -> str:
        return (
            f"Perform the access inside a @symbolic_function that receives the concrete object, e.g. "
            f"`@symbolic_function` def get_value(obj): return obj.{self.attribute_name}, then call "
            f"get_value(variable) inside the query."
        )


@dataclass(kw_only=True)
class UnsupportedExpressionTypeForDistinct(UsageError):
    """
    Raised when an expression type is not supported for distinct operation.

    For further details, see the section on `distinct` and its usage in aggregations in
    :doc:`/krrood/doc/eql/result_processors`.
    """

    unsupported_expression_type: type[SymbolicExpression]

    def error_message(self) -> str:
        return f"Distinct operation is not supported for expression type {self.unsupported_expression_type}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NoConditionsProvided(UsageError):
    """
    Raised when no conditions are provided to the where/having statement of a query.

    For further details, see the section on writing queries and `where` clauses in
    :doc:`/krrood/doc/eql/writing_queries`.
    """

    query: Query
    """
    The query that has no conditions in its where/having statement.
    """

    def error_message(self) -> str:
        return f"No conditions were provided to the where/having statement of the query {self.query}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class AmbiguousQueryAttribute(UsageError):
    """
    Raised when a condition takes an attribute from a query that selects several
    variables, leaving the attribute without a single subject.

    For further details, see the section on writing queries and `where` clauses in
    :doc:`/krrood/doc/eql/writing_queries`.
    """

    query: Query
    """
    The query the attribute was taken from.
    """

    attribute: SymbolicExpression
    """
    The attribute chain rooted at that query.
    """

    def error_message(self) -> str:
        return (
            f"{self.attribute._name_} takes an attribute from the query {self.query}, which "
            f"selects {len(self.query._selected_variables_)} variables, so the attribute has no "
            f"single subject."
        )

    def suggest_correction(self) -> str:
        return (
            "Take the attribute from the variable it belongs to, e.g. `body.name` instead of "
            "`query.name`, or index the query by that variable, e.g. `query[body].name`."
        )


@dataclass(kw_only=True)
class NotNumberLikeFieldError(UsageError):
    """
    Raised when accessing a field expected to be number-like (see
    :meth:`~krrood.entity_query_language.core.mapped_variable.Attribute.number_like_field`),
    but it does not exist or resolves to a non-numeric type.
    """

    attribute: Attribute
    """
    The attribute that was accessed.
    """

    resolved_type: type | None
    """
    The attribute's resolved type, or None if it does not exist at all.
    """

    def error_message(self) -> str:
        if self.resolved_type is None:
            return f"{self.attribute} does not exist."
        return f"{self.attribute} is {self.resolved_type}, not number-like."

    def suggest_correction(self) -> str:
        return f"give the queried type a number-valued '{self.attribute._attribute_name_}' field."


@dataclass(kw_only=True)
class MultipleValuesAlongAccessPath(UsageError):
    """
    Raised when a chain is followed from a value outside query evaluation and a step maps
    that value to several, leaving the rest of the chain without one value to follow.
    """

    chain: MappedVariable
    """
    The chain that was being followed.
    """

    step: MappedVariable
    """
    The step along it that reaches more than one value.
    """

    def error_message(self) -> str:
        return (
            f"{self.chain._name_} passes through {self.step._name_}, which reaches one "
            f"value per element rather than a single one, so the rest of the access "
            f"path has no one value to follow."
        )

    def suggest_correction(self) -> str:
        return (
            "Follow a chain whose every step maps one value to one value, or aggregate "
            "the collection instead of flattening it."
        )


@dataclass(kw_only=True)
class NoValueAlongAccessPath(UsageError):
    """
    Raised when a chain is followed from a value outside query evaluation and a step maps
    that value to none, leaving the rest of the chain with nothing to follow.
    """

    chain: MappedVariable
    """
    The chain that was being followed.
    """

    step: MappedVariable
    """
    The step along it that reaches no value.
    """

    instance: Any
    """
    The value the chain was being followed from.
    """

    def error_message(self) -> str:
        return (
            f"{self.chain._name_} passes through {self.step._name_}, which reaches no "
            f"value on the given {type(self.instance).__name__}, so the rest of the "
            f"access path has nothing to follow."
        )

    def suggest_correction(self) -> str:
        return (
            "Follow the chain from a value that has something at every step of it, or "
            "check for the missing one before following it."
        )


@dataclass(kw_only=True)
class UnselectedQueryVariable(UsageError):
    """
    Raised when a query over several variables is indexed by a variable it does not
    select, so the index names nothing in the rows the query yields.

    For further details, see the section on writing queries and `where` clauses in
    :doc:`/krrood/doc/eql/writing_queries`.
    """

    query: Query
    """
    The query that was indexed.
    """

    key: Any
    """
    What the query was indexed by.
    """

    def error_message(self) -> str:
        return (
            f"The query {self.query} was indexed by {self.key}, which is not one of the "
            f"variables it selects, so its rows hold nothing under that key."
        )

    def suggest_correction(self) -> str:
        selected = ", ".join(
            variable._name_ for variable in self.query._selected_variables_
        )
        return f"Index the query by one of the variables it selects: {selected}."


@dataclass(kw_only=True)
class ReadOnlyMapping(UsageError):
    """
    Raised when a value is written back through a chain whose step computes or picks its
    value instead of naming where that value is kept.
    """

    mapping: MappedVariable
    """
    The step the value would have been written through.
    """

    def error_message(self) -> str:
        return (
            f"{self.mapping._name_} does not name where its value is kept, so a value "
            f"cannot be written through it."
        )

    def suggest_correction(self) -> str:
        return (
            "Write through a step that names where the value is kept: an attribute, or "
            "an index by the key it is stored under."
        )


@dataclass(kw_only=True)
class NestedAggregationError(UsageError):
    """
    Raised when an aggregation is nested within another aggregation.

    For further details, see the "Features and Constraints" section
    regarding nested aggregations in
    :doc:`/krrood/doc/eql/result_processors`.
    """

    parent_aggregator: Aggregator
    """
    The parent aggregator.
    """

    def error_message(self) -> str:
        return (
            f"Aggregator {self.parent_aggregator} has a child aggregator {self.parent_aggregator._child_}."
            f"Aggregations cannot be nested within another aggregation unless the inner aggregation is explicitly "
            f"grouped, E.g. eql.max(eql.count(...).grouped_by(...)) ), or wrapped in an entity query, "
            f"E.g. eql.max(entity(eql.count(...)))"
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class AggregationUsageError(UsageError):
    """
    Raised when there is an incorrect usage of aggregation in the entity query language
    API.

    For further details, see :doc:`/krrood/doc/eql/result_processors`.
    """

    query: Query | None = field(default=None, kw_only=True)
    """
    The query that contains the aggregation.
    """


@dataclass(kw_only=True)
class UnsupportedAggregationOfAGroupedByVariable(AggregationUsageError):
    """
    Raised when there is an aggregation over a grouped_by variable that is not Count.

    For further details, see :doc:`/krrood/doc/eql/result_processors`.
    """

    grouped_by: GroupedBy
    """
    The grouped_by operation that contains the grouped_by variable that is being
    aggregated over.
    """

    def error_message(self) -> str:
        return (
            f"Aggregation over grouped_by variable that is not Count "
            f"{self.grouped_by.aggregators_of_grouped_by_variables} in the grouped_by operation"
            f" {self.grouped_by}"
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NonAggregatedSelectedVariablesError(AggregationUsageError):
    """
    Raised when a non-aggregated and not grouped_by variable(s) is selected along with
    an aggregated variable.

    For further details, see :doc:`/krrood/doc/eql/result_processors`.
    """

    grouped_by_builder: GroupedByBuilder
    """
    The builder class for the GroupedDataSource operation.
    """

    non_aggregated_variables: list[Selectable]
    """
    The non-aggregated selected variables.
    """

    aggregated_variables: list[Selectable]
    """
    The aggregated variables.
    """

    def error_message(self) -> str:
        return (
            f"The variables {self.non_aggregated_variables} are neither aggregated nor grouped by, they cannot be selected"
            f" along with the aggregated variables {self.aggregated_variables}. You can only select variables that are"
            f" either aggregated or are in the grouped by variables {self.grouped_by_builder.variables_to_group_by}."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NonAggregatorInHavingConditionsError(AggregationUsageError):
    """
    Raised when a non-aggregator is used in a having condition.

    For further details, see :doc:`/krrood/doc/eql/result_processors`.
    """

    non_aggregators: tuple[Selectable, ...]

    def error_message(self) -> str:
        return f"The having condition of the query {self.query} contains non-aggregators {self.non_aggregators}."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class AggregatorInWhereConditionsError(AggregationUsageError):
    """
    Raised when an aggregator is used in a where condition.

    For further details, see :doc:`/krrood/doc/eql/result_processors`.
    """

    aggregators: tuple[Aggregator, ...]
    """
    The aggregators in the where condition.
    """

    def error_message(self) -> str:
        return f"The where condition of the query {self.query} contains aggregators {self.aggregators}."

    def suggest_correction(self) -> str:
        return (
            "if you want to filter using aggregators, use `QueryObjectquery.having()` instead, or wrap the "
            "aggregator in a subquery e.g. `an(entity(...).where(entity(eql.count(...)) > n))`."
        )


@dataclass(kw_only=True)
class WrongSelectableType(UsageError):
    """
    Raised when a wrong variable type is given to the select() statement.

    For further details, see the sections on `entity()`, `set_of()`, and `variable()` in
    :doc:`/krrood/doc/eql/writing_queries`.
    """

    wrong_variable_type: type
    expected_types: list[type]

    def error_message(self) -> str:
        return f"Select expects one of {self.expected_types}, instead {self.wrong_variable_type} was given."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class LiteralConditionError(UsageError):
    """
    Raised when a literal (i.e. a non-variable) condition is given to the query.
    Example:
        >>> a = True
        >>> body = let(Body, None)
        >>> query = an(entity(body, a))
    This could also happen when you are using a predicate or a symbolic_function and all the given arguments are literals.
    Example:
        >>> predicate = HasType(variable=Body("Body1"), types_=Body)
        >>> query = an(entity(let(Body, None), predicate))
    So make sure that at least one of the arguments to the predicate or symbolic function are variables.

    For further details, see the warning about literal conditions in :doc:`/krrood/doc/eql/writing_queries`.
    """

    query: Query
    """
    The query that contains the literal condition.
    """

    literal_conditions: list[Any]
    """
    The literal conditions that are given to the query.
    """

    def error_message(self) -> str:
        return (
            f"The following Literal {self.literal_conditions} was given to the query {self.query}."
            f"Literal conditions are not allowed in queries, as they are always"
            f"either True or False, independent on any other values/bindings in the query"
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class CannotProcessResultOfGivenChildType(UsageError):
    """
    Raised when the entity query language API cannot process the results of a given
    child type during evaluation.

    For further details, see :doc:`/krrood/doc/eql/result_processors`.
    """

    unsupported_child_type: type
    """
    The unsupported child type.
    """

    def error_message(self) -> str:
        return (
            f"The child type {self.unsupported_child_type} cannot have its results processed"
            f" during evaluation because it doesn't implement the `_process_result_` method."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NonPositiveLimitValue(UsageError):
    """
    Raised when a limit value for the query results is not positive.

    For further details, see :doc:`/krrood/doc/eql/result_processors`.
    """

    wrong_limit_value: int

    def error_message(self) -> str:
        return (
            f"Quantifier limit value must be a positive integer (i.e., greater than 0),"
            f" instead got {self.wrong_limit_value}"
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class UnsupportedOperation(UsageError):
    """
    Raised when an operation is not supported by the entity query language API.

    For further details, see :doc:`/krrood/doc/eql/logical_operators` and
    :doc:`/krrood/doc/eql/comparators`.
    """

    ...


@dataclass(kw_only=True)
class UnSupportedOperand(UnsupportedOperation):
    """
    Raised when an operand is not supported by the operation.

    For further details, see :doc:`/krrood/doc/eql/logical_operators` and
    :doc:`/krrood/doc/eql/comparators`.
    """

    operation: type[SymbolicExpression]
    """
    The operation used.
    """

    unsupported_operand: Any
    """
    The operand that is not supported by the operation.
    """

    def error_message(self) -> str:
        return f"{self.unsupported_operand} cannot be used as an operand for {self.operation} operations."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class UnsupportedNegation(UnsupportedOperation):
    """
    Raised when negating quantifiers.

    For further details, see the section on negation in
    :doc:`/krrood/doc/eql/logical_operators`.
    """

    operation_type: type[SymbolicExpression]
    """
    The type of the operation that is being negated.
    """

    def error_message(self) -> str:
        return (
            f"Symbolic NOT operations on {self.operation_type} types"
            f" operands are not allowed, as negating them is most likely not what you want"
            f" because it is ambiguous and can be very expensive to compute."
        )

    def suggest_correction(self) -> str:
        return "negate the conditions instead: `not_(condition)` instead of `not_(an(entity(..., condition)))`."


@dataclass(kw_only=True)
class QuantificationSpecificationError(UsageError):
    """
    Raised when the quantification constraints specified on the query results are
    invalid or inconsistent.

    For further details, see :doc:`/krrood/doc/eql/result_quantifiers`.
    """


@dataclass(kw_only=True)
class QuantificationConsistencyError(QuantificationSpecificationError):
    """
    Raised when the quantification constraints specified on the query results are
    inconsistent.

    For further details, see :doc:`/krrood/doc/eql/result_quantifiers`.
    """

    ...


@dataclass(kw_only=True)
class InvalidQuantificationRangeError(QuantificationConsistencyError):
    """
    Raised when the upper quantification bound is smaller than the lower bound.

    For further details, see :doc:`/krrood/doc/eql/result_quantifiers`.
    """

    at_least: Any
    """
    The lower bound of the quantification range.
    """

    at_most: Any
    """
    The upper bound of the quantification range.
    """

    def error_message(self) -> str:
        return f"at_most {self.at_most} cannot be less than at_least {self.at_least}."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NegativeQuantificationError(QuantificationConsistencyError):
    """
    Raised when the quantification constraints specified on the query results have a
    negative value.

    For further details, see :doc:`/krrood/doc/eql/result_quantifiers`.
    """

    def error_message(self) -> str:
        return "ResultQuantificationConstraint must be a non-negative integer."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class InvalidChildType(UsageError):
    """
    Raised when an invalid entity type is given to the quantification operation.

    For further details, see :doc:`/krrood/doc/eql/writing_queries`.
    """

    invalid_child_type: type
    """
    The invalid child type.
    """

    correct_child_types: list[type]
    """
    The list of valid child types.
    """

    def error_message(self) -> str:
        return f"The child type {self.invalid_child_type} is not valid. It must be a subclass of {self.correct_child_types}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NoExpressionFoundForGivenID(DataclassException):
    """
    Raised when no expression is found for the given expression ID.
    """

    symbolic_expression: SymbolicExpression
    """
    The current symbolic expression being evaluated.
    """

    expression_id: uuid.UUID
    """
    The ID of the expression that was not found.
    """

    def error_message(self) -> str:
        return f"No expression found for ID: {self.expression_id} during evaluation of {self.symbolic_expression}."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class ClassDiagramError(DataclassException):
    """
    An error related to the class diagram.

    For further details, see :doc:`/krrood/doc/eql/domain_mapping`.
    """


@dataclass(kw_only=True)
class NoneWrappedFieldError(ClassDiagramError):
    """
    Raised when a field of a class is not wrapped by a WrappedField.

    For further details, see :doc:`/krrood/doc/eql/domain_mapping`.
    """

    clazz: type
    attr_name: str

    def error_message(self) -> str:
        return f"Field '{self.attr_name}' of class '{self.clazz.__name__}' is not wrapped by a WrappedField."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class SelfReferentialInsertionError(DataclassException):
    """
    Raised when insert_at would create a self-referential selector node.
    """

    anchor: SymbolicExpression = field(kw_only=True)
    """
    The existing rule-tree node that the new condition would have been spliced onto.
    """

    def error_message(self) -> str:
        return (
            f"The new condition is the same node as the anchor {self.anchor!r} — "
            "this would create a self-referential Refinement/Alternative and corrupt "
            "the anchor's conclusions."
        )

    def suggest_correction(self) -> str:
        return "Provide a condition that is a different node than the anchor."


@dataclass(kw_only=True)
class NoChildToReplace(DataclassException):
    """
    Raised when trying to replace a child of an expression that has no children.
    """

    expression: SymbolicExpression
    """
    The expression that has no children.
    """

    old_child: SymbolicExpression
    """
    The child that was attempted to be replaced.
    """

    new_child: SymbolicExpression
    """
    The new child that was attempted to be set.
    """

    def error_message(self) -> str:
        return f"Expression '{self.expression}' has no child '{self.old_child}' to replace with '{self.new_child}'."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class GenerativeBackendQueryIsNotUnderspecifiedVariable(DataclassException):
    """
    Exception raised when a query is not a match inside a generative backend.
    """

    expression: Query
    """
    The query that was passed to the generative backend.
    """

    def error_message(self) -> str:
        return f"Query {self.expression} is not an underspecified variable inside a generative backend."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class StatedElementsBetweenEllipsesInPattern(DataclassException):
    """
    Raised when a list or tuple in a pattern states elements between two ``...``, which
    stand for any number of elements each, so no position of those elements is known.
    """

    elements: list | tuple
    """
    The list or tuple the pattern states.
    """

    def error_message(self) -> str:
        return (
            f"The pattern {self.elements} states elements between two '...', so their "
            f"positions in the list are unknown."
        )

    def suggest_correction(self) -> str:
        return (
            "State elements only before the first '...' and after the last one, or "
            "constrain the elements in between with a where condition."
        )


@dataclass(kw_only=True)
class MisplacedEllipsis(DataclassException, TypeError):
    """
    Raised when a pattern states ``...`` for a field holding a collection or one the
    factory does not take, or as its only positional argument, where ``...`` stands only
    for elements of a list, tuple or set or for the value of a field.
    """

    match: AbstractMatchExpression
    """
    The match whose pattern states ``...``.
    """

    field_name: str | None
    """
    The field the pattern states ``...`` for; ``None`` for a positional ``...``.
    """

    def error_message(self) -> str:
        place = (
            "as its positional argument"
            if self.field_name is None
            else f"for the field '{self.field_name}'"
        )
        return (
            f"The pattern of '{self.match}' states '...' {place}, and '...' stands only "
            f"for elements of a list, tuple or set or for the value of a field the "
            f"factory takes that holds no collection."
        )

    def suggest_correction(self) -> str:
        return (
            "State the elements of a collection, each '...' standing for any number "
            "of them, or leave the field out: a selective backend reads it as any value, "
            "and a generative backend generates it as its unstated_field_treatment says."
        )


@dataclass(kw_only=True)
class InvalidFieldOfDomain(DataclassException, TypeError):
    """
    Raised when the field a domain is stated for is not an attribute of a variable.
    """

    stated_field: Any
    """
    What the domain is stated for.
    """

    def error_message(self) -> str:
        return f"{self.stated_field!r} is not an attribute of a variable."

    def suggest_correction(self) -> str:
        return (
            "Name the field by a variable of the class that has it, e.g. "
            "domain_if_present(variable(GraspStep).gripper, grippers)."
        )


@dataclass(kw_only=True)
class DomainOfCollectionField(DataclassException, TypeError):
    """
    Raised when the field a domain is stated for holds a collection.
    """

    owner_type: type
    """
    The class that has the field.
    """

    field_name: str
    """
    The name of the field.
    """

    def error_message(self) -> str:
        return (
            f"The field '{self.field_name}' of {self.owner_type.__name__} holds a "
            f"collection, whose value is not one object of a domain."
        )

    def suggest_correction(self) -> str:
        return "State the elements of the collection in the pattern, each with its own domain."


@dataclass(kw_only=True)
class MisplacedDomainIfPresent(DataclassException, TypeError):
    """
    Raised when a domain of a field that may be present is used as a condition, or in a
    pattern whose instances are selected rather than generated.
    """

    def error_message(self) -> str:
        return (
            "domain_if_present says what a generated field is chosen among; it is no "
            "condition that instances satisfy."
        )

    def suggest_correction(self) -> str:
        return (
            "Pass it directly to the where of a pattern that a generative backend "
            "evaluates, not inside and_, or_ or not_."
        )


@dataclass(kw_only=True)
class UnstatedFieldCannotBeGenerated(DataclassException):
    """
    Raised when generating instances of a pattern meets a field the pattern does not
    state, that cannot be generated and that has no default.
    """

    owner_type: type
    """
    The class the pattern builds.
    """

    field_name: str
    """
    The field that is not stated.
    """

    def error_message(self) -> str:
        return (
            f"The field '{self.field_name}' of {self.owner_type.__name__} is not "
            f"stated, has no default and cannot be generated."
        )

    def suggest_correction(self) -> str:
        return (
            "State a value for the field in the pattern, or evaluate with a backend "
            "that can generate values of its type."
        )


@dataclass(kw_only=True)
class SequencePatternForUnorderedCollection(DataclassException, TypeError):
    """
    Raised when a pattern states the elements of a collection without order, such as a
    set, as a list or tuple, whose positions the collection does not have.
    """

    match: AbstractMatchExpression
    """
    The match whose pattern states the elements.
    """

    field_name: str
    """
    The field holding the collection.
    """

    def error_message(self) -> str:
        return (
            f"The pattern of '{self.match}' states the elements of the field "
            f"'{self.field_name}' as a list or tuple, but the field holds a collection "
            f"without order."
        )

    def suggest_correction(self) -> str:
        return "State the elements as a set, such as {a(Part), ...}."


@dataclass(kw_only=True)
class RequiredFieldsFormACycle(UnstatedFieldCannotBeGenerated):
    """
    Raised when an unstated field without a default holds an instance of a class that
    a pattern enclosing it already builds, so generation it as a nested pattern never ends.
    """

    def error_message(self) -> str:
        """
        Unlike :meth:`UnstatedFieldCannotBeGenerated.error_message`, names the cycle.
        """
        return (
            f"The field '{self.field_name}' of {self.owner_type.__name__} is not "
            f"stated, has no default and holds an instance of a class an enclosing "
            f"pattern builds, so generation it would never end."
        )

    def suggest_correction(self) -> str:
        """
        Unlike :meth:`UnstatedFieldCannotBeGenerated.suggest_correction`, only stating the
        field helps.
        """
        return "State a value for the field in the pattern."


@dataclass(kw_only=True)
class BackendCannotEvaluateCause(DataclassException):
    """
    Raised when a match with a :class:`~krrood.entity_query_language.operators.causal.Cause`
    (``cause``) intervention is evaluated with a backend that has no notion of a
    causal graph to search over, and that backend was configured (via
    ``raise_on_unresolvable_cause=True``) to fail loudly instead of warning and treating
    the intervention as an ordinary unspecified field.
    """

    match: Match
    """
    The match that has a ``Cause`` attribute.
    """

    backend_type: type[QueryBackend]
    """
    The type of the backend that cannot evaluate the intervention causally.
    """

    def error_message(self) -> str:
        return (
            f"{self.match} contains a cause intervention, which {self.backend_type.__name__} "
            f"cannot evaluate causally: it has no notion of a causal graph to intervene on."
        )

    def suggest_correction(self) -> str:
        return "Evaluate with a ProbabilisticBackend backed by a CausalCircuit-aware model registry."


@dataclass(kw_only=True)
class BackendCannotReadState(DataclassException):
    """
    Raised when an evaluation is given a state to read ground terms from, but its
    backend computes values where no state can reach them, such as in a database.
    """

    backend_type: type[QueryBackend]
    """
    The type of the backend that cannot read the state.
    """

    def error_message(self) -> str:
        return (
            f"{self.backend_type.__name__} cannot read a state: it computes the values "
            f"of attributes, indexes and calls without reading them through the "
            f"evaluation context."
        )

    def suggest_correction(self) -> str:
        return (
            "Evaluate with a backend whose reads_state holds, such as "
            "EntityQueryLanguageBackend, or evaluate without a state."
        )


@dataclass(kw_only=True)
class BackendCannotEvaluateProbabilisticQuery(DataclassException):
    """
    Raised when a
    :class:`~krrood.parametrization.probabilistic_queries.ProbabilisticQuery`
    is evaluated with any backend other than
    :class:`~krrood.parametrization.probabilistic_backend.ProbabilisticBackend`.

    Querying a probabilistic model directly is a probabilistic operation, not a data
    selection, so most of these have no native/SQL evaluation strategy at all --
    unlike every other query construct in this package. The one exception is
    :class:`~krrood.parametrization.probabilistic_queries.Probability`
    (``probability_of(...)``), which *does* evaluate natively (counting matching rows
    over an enumerable domain) and never raises this; ``distribution_of(...)`` still
    does, unconditionally.
    """

    expression: ProbabilisticQuery
    """
    The probabilistic query that was evaluated.
    """

    def error_message(self) -> str:
        return (
            f"{self.expression} cannot be evaluated natively: querying a probabilistic "
            f"model directly is a probabilistic operation, not a data selection."
        )

    def suggest_correction(self) -> str:
        return "Evaluate with a ProbabilisticBackend backed by a model registry, e.g. .evaluate(backend=ProbabilisticBackend(...))."


@dataclass(kw_only=True)
class EvidenceHasZeroProbability(DataclassException):
    """
    Raised when a
    :class:`~krrood.parametrization.probabilistic_queries.Probability`
    is conditioned on evidence that has zero probability, which leaves the conditional
    probability undefined.
    """

    expression: Probability
    """
    The probability query whose evidence has zero probability.
    """

    def error_message(self) -> str:
        return (
            f"{self.expression} is undefined: its evidence has zero probability, so "
            f"there is nothing to condition on."
        )

    def suggest_correction(self) -> str:
        return "Condition on evidence that the model or the domain can satisfy."


@dataclass(kw_only=True)
class CalledMatchMultipleTimes(DataclassException):
    """
    Exception raised when a match expression is called multiple times.
    """

    match: AbstractMatchExpression

    def error_message(self) -> str:
        return (
            f"Match expression '{self.match}' was called multiple times. "
            f"Match acts like a constructor and hence should not be called multiple times. "
            f"Invoking the `__call__` method multiple times has unexpected side effects."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class AmbiguousQuerySubject(UsageError):
    """
    Raised when a condition uses a query that selects several variables as a value,
    leaving it without a single subject to stand for.
    """

    query: Query
    """
    The query that was used as a value in its own condition.
    """

    def error_message(self) -> str:
        return (
            f"The query {self.query} selects {len(self.query._selected_variables_)} "
            f"variables, so using it as a value in its own condition has no single "
            f"subject to stand for."
        )

    def suggest_correction(self) -> str:
        return (
            "Use the variable the value belongs to, e.g. `body == other`, or index the "
            "query by that variable, e.g. `query[body] == other`."
        )


@dataclass(kw_only=True)
class PositionalArgumentsInMatchPattern(DataclassException, TypeError):
    """
    Raised when the parentheses that state a match's pattern are given positional
    arguments, which a pattern of named fields has no place for.
    """

    match: AbstractMatchExpression
    """
    The match whose pattern was given positional arguments.
    """

    arguments: tuple[Any, ...]
    """
    The positional arguments that were given.
    """

    def error_message(self) -> str:
        return (
            f"Match expression '{self.match}' was given the positional arguments "
            f"{self.arguments} where its pattern is stated, and a pattern names fields."
        )

    def suggest_correction(self) -> str:
        return (
            "Name the fields to match, as in `a(Drawer)(handle=a(Handle))`. To call a "
            "matched "
            "instance that is itself callable, state the pattern first and call the "
            "result: `an(Adder)(offset=1)(2)`, or `an(Adder)(2)` for an empty pattern."
        )


@dataclass(kw_only=True)
class CalledMatchAfterResolution(DataclassException):
    """
    Raised when a match expression is called with keyword arguments after it was already
    resolved into its query expression, so the keyword arguments could no longer
    constrain the query.
    """

    match: AbstractMatchExpression
    """
    The match that was called after its resolution.
    """

    def error_message(self) -> str:
        return (
            f"Match expression '{self.match}' was called after it was already resolved "
            f"into its query expression (symbolic attribute access and `where` both "
            f"resolve a match). The keyword arguments can no longer constrain the query."
        )

    def suggest_correction(self) -> str:
        return (
            "Pass the keyword arguments before accessing attributes or calling `where`."
        )


@dataclass(kw_only=True)
class UnderspecifiedStatementInfeasibleForEntityQueryLanguageGeneration(
    DataclassException
):
    """
    Raised when deterministic generation meets a field to generate whose values it cannot
    enumerate.
    """

    attribute_match: AttributeMatch
    """
    The attribute match of the field.
    """

    def error_message(self) -> str:
        return (
            "If you want to use EQL to generate answers, "
            f"assignments in underspecified queries must be concrete objects or a symbolic expression. "
            f"A field left to be generated must hold an Enum, otherwise EQL can't "
            f"generate it. "
            f"Got {self.attribute_match.name_from_variable_access_path} = {self.attribute_match.assigned_variable._type_}."
        )

    def suggest_correction(self) -> str:
        return (
            "if you're looking for more flexible generations, try ProbabilisticBackend."
        )


@dataclass(kw_only=True)
class UnboundPatternVariable(UsageError):
    """
    Raised when an instance is constructed from bindings that leave a variable of the
    match's pattern without a value, and the pattern states none for it either.
    """

    attribute_match: AttributeMatch
    """
    The attribute match whose assigned variable the bindings do not bind.
    """

    def error_message(self) -> str:
        return (
            f"The bindings give no value to the variable assigned to "
            f"'{self.attribute_match}', so the instance cannot be constructed."
        )

    def suggest_correction(self) -> str:
        return (
            "Bind every variable of the pattern, keyed by the identifier of the "
            "variable assigned to its attribute."
        )


@dataclass(kw_only=True)
class NoAttributeWithAccessPathName(UsageError):
    """
    Raised when a match's pattern assigns a variable to no attribute whose access path
    has the requested name.
    """

    match: Match
    """
    The match whose pattern was searched.
    """

    access_path_name: str
    """
    The requested name of an attribute's access path.
    """

    def error_message(self) -> str:
        return (
            f"The pattern of '{self.match}' assigns a variable to no attribute whose "
            f"access path is named '{self.access_path_name}'."
        )

    def suggest_correction(self) -> str:
        return (
            "Name the access path from the matched class, e.g. 'Rectangle.width', and "
            "leave the attribute unstated so that it is generated, or give it a value in the "
            "pattern."
        )


@dataclass(kw_only=True)
class CausesEffectRequiresEqualityComparator(UsageError):
    """
    Raised when a :func:`~krrood.entity_query_language.query.match.Match.causes_effect`
    condition is not an equality comparator (or a conjunction of equality comparators).

    A causal effect must be expressed as ``attribute == value`` (or several such
    comparisons ANDed together), the same restriction Pearl's atomic point-intervention
    ``do(X=x)`` already implies: you can ask what causes an attribute to equal a value,
    not what causes it to satisfy an inequality or an arbitrary relation to another
    attribute.
    """

    condition: SymbolicExpression
    """
    The condition that is not an equality comparator or conjunction thereof.
    """

    def error_message(self) -> str:
        return (
            f"causes_effect(...) requires an equality comparator (attribute == value) "
            f"or a conjunction of equality comparators, got {self.condition}."
        )

    def suggest_correction(self) -> str:
        return (
            "Compare an attribute against a literal value with `==`, e.g. "
            "`match.causes_effect(match.status == SUCCESS)`, combining "
            "several such comparisons with `and_` if needed."
        )


@dataclass(kw_only=True)
class NoCausesEffectConditionForCause(DataclassException):
    """
    Raised when a :class:`~krrood.entity_query_language.operators.causal.Cause` (``cause``)
    is present in a match but no
    :meth:`~krrood.entity_query_language.query.match.Match.causes_effect` condition
    declares which variable it should optimize for.
    """

    expression: Query
    """
    The query that has a ``Cause`` but no declared effect.
    """

    def error_message(self) -> str:
        return (
            f"{self.expression} has a cause intervention but no causes_effect(...) "
            f"condition, so there is nothing to search for the best intervention region "
            f"against."
        )

    def suggest_correction(self) -> str:
        return (
            "Add a causes_effect(...) condition declaring the effect, e.g. "
            "`match.causes_effect(match.status == SUCCESS)`."
        )


@dataclass(kw_only=True)
class NoCauseVariablesForRanking(DataclassException):
    """
    Raised when
    :meth:`~krrood.parametrization.probabilistic_backend.ProbabilisticBackend.rank_causes` is
    called on a match with no :class:`~krrood.entity_query_language.operators.causal.Cause`
    (``cause``) fields to rank.
    """

    expression: Query
    """
    The query that has no ``Cause`` fields.
    """

    def error_message(self) -> str:
        return f"{self.expression} has no cause fields, so there is nothing to rank."

    def suggest_correction(self) -> str:
        return "Mark at least one field with cause before calling rank_causes()."


@dataclass(kw_only=True)
class MatchTypeCannotBeDetermined(DataclassException):
    """
    Raised when a match fails at inferring its type.
    """

    match: Match
    """
    The match that failed to infer its type.
    """

    def error_message(self) -> str:
        return (
            f"Match type cannot be determined for {self.match}. "
            f"Tried to infer the type from {self.match._factory_}."
            f"The factory given to the match must ether be a classmethod the returns its class or a "
            f"method where the return type is a class which has been concretely imported (not via "
            f"TYPE_CHECKING). If that is not an option for you, set the `target_type` keyword "
            f"argument of `an`/`the`."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class ResultTypeIsNotAType(DataclassException):
    """
    Raised when an instantiated variable is given a result type that is not a type.
    """

    result_type: Any
    """
    The value given as the result type.
    """

    def error_message(self) -> str:
        return f"The result type of an instantiated variable must be a type, got {self.result_type!r}."

    def suggest_correction(self) -> str:
        return (
            "Pass the type of the built value as the result type, and a function or factory "
            "method that builds it as the factory."
        )


@dataclass(kw_only=True)
class ResultTypeCannotBeDetermined(DataclassException):
    """
    Raised when the type of the values an instantiated variable binds is neither given
    nor named by the return annotation of the callable that builds them.
    """

    factory: Callable[..., Any]
    """
    The callable whose return annotation names no type.
    """

    def error_message(self) -> str:
        return f"Cannot determine the type of the values {self.factory!r} builds: its return annotation names no type."

    def suggest_correction(self) -> str:
        return f"Annotate the return type of {self.factory!r} with the type it builds."


@dataclass(kw_only=True)
class ModelingError(DataclassException):
    """
    Exception raised when there's an error in the model (classes, functions, etc.)
    definition.
    """


@dataclass(kw_only=True)
class WrongPropertyReturnStatementImplementation(ModelingError):
    """
    Exception raised when the implementation of a return statement of a property of a
    class is wrong.
    """

    property_object: property
    """
    The property that is wrongly implemented.
    """

    reason: str
    """
    The reason for the wrong property.
    """

    clazz: type | None = None
    """
    The class that has the property.
    """

    def error_message(self) -> str:
        clazz = self.clazz if self.clazz is not None else "UNKNOWN_CLASS"
        return (
            f"The implementation of the property {self.property_object} of the class {clazz} is wrong, "
            f"the reason is: {self.reason}"
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NoReturnStatementInProperty(ModelingError):
    """
    Exception raised when the implementation of a property has no return statement.
    """

    property_object: property
    """
    The property that is wrongly implemented.
    """

    clazz: type | None = None
    """
    The class that has the property.
    """

    def error_message(self) -> str:
        clazz = self.clazz if self.clazz is not None else "UNKNOWN_CLASS"
        return f"The implementation of the property {self.property_object} of the class {clazz} has no return statement"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class EffectNotIdentified(DataclassException):
    """
    Raised when the causal structure learned for a query's class does not identify the
    effect of a cause on the query's effect by adjusting for the variables the query
    names.
    """

    cause: krrood.random_events.variable.Variable
    """
    The cause variable.
    """

    effect: krrood.random_events.variable.Variable
    """
    The effect variable.
    """

    identification: Identification
    """
    What the learned structure says about the effect: a
    :class:`~krrood.probabilistic_models.causal_structure.identification.PartiallyIdentifiedEffect`
    or an
    :class:`~krrood.probabilistic_models.causal_structure.identification.UnidentifiedEffect`.
    """

    def error_message(self) -> str:
        return (
            f"The learned causal structure does not identify the effect of "
            f"'{self.cause.name}' on '{self.effect.name}': {self.identification}."
        )

    def suggest_correction(self) -> str:
        if self.identification.correction is not None:
            return self.identification.correction
        return (
            "Name more of the variables in the query, add domain causal knowledge that "
            "orients the undirected edges, or mark the confounders yourself."
        )


@dataclass(kw_only=True)
class VariableNotInCausalGraph(DataclassException):
    """
    Raised when a causal query's cause or effect has no node in the causal structure
    learned for its class.
    """

    variable: krrood.random_events.variable.Variable
    """
    The variable.
    """

    def error_message(self) -> str:
        return (
            f"The learned causal structure has no node for the variable "
            f"'{self.variable.name}'."
        )

    def suggest_correction(self) -> str:
        return "Learn the structure over the variables the query's model is fitted on."


@dataclass(kw_only=True)
class NoLearnedCausalStructure(DataclassException):
    """
    Raised when a causal query needs the learned causal structure of its class and the
    backend has none for that class.
    """

    expression: Query
    """
    The query.
    """

    queried_class: type
    """
    The class the query asks about.
    """

    def error_message(self) -> str:
        return (
            f"{self.expression} needs a learned causal structure, and the backend has "
            f"none for {self.queried_class.__name__}."
        )

    def suggest_correction(self) -> str:
        return (
            "Learn the structure of the class and give it to the ProbabilisticBackend "
            "in causal_structures."
        )


@dataclass(kw_only=True)
class ProbabilisticLibrariesNotInstalled(DataclassException):
    """
    Raised when a probabilistic query is built while a library it needs is not
    installed.
    """

    missing_libraries: tuple[ProbabilisticLibrary, ...]
    """
    The libraries that are not installed.
    """

    def error_message(self) -> str:
        return (
            f"Probabilistic queries need the libraries "
            f"{', '.join(self.missing_libraries)}, which are not installed."
        )

    def suggest_correction(self) -> str:
        distribution_names = " and ".join(
            library.distribution_name for library in self.missing_libraries
        )
        return f"Install {distribution_names} to build probabilistic queries."
