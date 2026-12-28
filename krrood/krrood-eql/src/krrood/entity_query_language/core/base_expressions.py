"""
This module defines the fundamental symbolic expression classes for the Entity Query
Language.

It contains the base classes for all expressions, results, and binding management used
during query evaluation.
"""

from __future__ import annotations

import itertools
import operator
import uuid
import weakref
from abc import ABC, abstractmethod
from collections import UserDict
from contextlib import AbstractContextManager
from copy import copy
from dataclasses import dataclass, field, replace
from functools import cached_property
from types import EllipsisType
from uuid import UUID

from ordered_set import OrderedSet
from typing_extensions import (
    Collection,
    Dict,
    Any,
    ClassVar,
    Iterable,
    Iterator,
    Self,
    TYPE_CHECKING,
    Generic,
    TypeAlias,
)

from krrood.class_diagrams.collection_kind import CollectionKind
from krrood.entity_query_language.evaluation_context import (
    EvaluationContext,
    get_evaluation_context,
)
from krrood.entity_query_language.exceptions import NoExpressionFoundForGivenID
from krrood.entity_query_language.utils import (
    T,
    cartesian_product_while_passing_the_bindings_around,
    is_iterable,
    make_list,
    make_set,
)
from krrood.patterns.role import Role
from krrood.symbol_graph.symbol_graph import SymbolGraph

if TYPE_CHECKING:
    from krrood.entity_query_language.query.match import Match
    from krrood.entity_query_language.rules.conclusion import Conclusion, ConclusionType
    from krrood.entity_query_language.core.mapped_variable import MappedVariable
    from krrood.entity_query_language.core.variable import Variable
    from krrood.entity_query_language.query.query import Query
    from krrood.entity_query_language.backends import QueryBackend
    from krrood.entity_query_language.ground_term import TermReader
    from krrood.entity_query_language.query.unstated_field_generation import (
        UnstatedFieldGeneration,
    )

Bindings: TypeAlias = Dict[uuid.UUID, Any]
"""
A dictionary for expressions' bindings in EQL that maps the expression's unique
identifier to its value.
"""


@dataclass(kw_only=True)
class RuleTreeContext:
    """
    A ``with``-block anchor together with the parent edge its rule tree reaches it by.

    A shared node has several parents, so which parent a rule-tree edit must happen above
    is only defined relative to the branch that is asking. Recording that edge when the
    block is entered keeps the answer independent of which parent happened to be attached
    first.
    """

    condition: SymbolicExpression
    """
    The condition node the ``with`` block anchors on.
    """

    owning_parent: SymbolicExpression | None
    """
    The parent through which the asking rule tree reaches :attr:`condition`, kept current
    by whoever splices a new node into that edge.
    """


class HasExpression(ABC):
    """
    Anything verbalization/build steps can resolve to a single underlying
    :class:`SymbolicExpression` to scan or build, regardless of what kind of object
    routes to it (a plain expression, a :class:`~krrood.entity_query_language.query.match.Match`,
    a :class:`~krrood.parametrization.probabilistic_queries.ProbabilisticQuery`,
    ...). Callers use :meth:`_get_expression_` polymorphically instead of an
    ``isinstance`` chain over every such wrapper type.
    """

    @abstractmethod
    def _get_expression_(self) -> SymbolicExpression:
        """
        :return: The ``SymbolicExpression`` this object represents or wraps.
        """

    def _state_fields_to_generate_(
        self, *, generation: UnstatedFieldGeneration
    ) -> None:
        """
        State, in every pattern this is or offers as an alternative, the fields it does
        not state and that the generation generates; something that is no pattern
        states none.

        :param generation: What generates the fields.
        """


class Operand(ABC):
    """
    Something that can stand where an expression is expected as an operand, which it does
    by contributing the expression it stands for.
    """

    @property
    @abstractmethod
    def _symbolic_expression_(self) -> SymbolicExpression:
        """
        :return: The expression this contributes where an operand is expected.
        """

    def _quantifier_operands_(
        self, *, condition: Any
    ) -> tuple[SymbolicExpression, Any]:
        """
        :param condition: The condition a quantifier over this states.
        :return: The variable the quantifier ranges over and the condition it states of
            each value, which are this operand's expression and *condition*.
        """
        return self._symbolic_expression_, condition


class MatchAssignedValue(ABC):
    """
    Something that can be assigned to an attribute in a match pattern, which it does by
    standing for a variable in that attribute's condition.
    """

    @abstractmethod
    def _assigned_variable_(self, *, attribute_type: type | None) -> SymbolicExpression:
        """
        :param attribute_type: The type of the attribute this is assigned to.
        :return: The variable this stands for in that attribute's condition.
        """


@dataclass(kw_only=True, eq=False)
class SymbolicExpression(
    AbstractContextManager, HasExpression, Operand, MatchAssignedValue
):
    """
    Base class for all symbolic expressions.

    Symbolic expressions form a rooted directed acyclic graph and are evaluated lazily
    to produce bindings for variables, subject to logical constraints.
    """

    _id_: uuid.UUID = field(init=False, repr=False, default_factory=uuid.uuid4)
    """
    Unique identifier of this node.
    """

    _conclusions_: set[Conclusion] = field(init=False, default_factory=set)
    """
    Set of conclusion expressions attached to this node, these are evaluated when the
    truth value of this node is true during evaluation.
    """

    _symbolic_expression_stack_: ClassVar[list[RuleTreeContext]] = []
    """
    The current stack of symbolic expressions that has been entered using the ``with``
    statement, each paired with the parent edge its rule tree reaches it by.
    """

    _children_: list[SymbolicExpression] = field(
        init=False, repr=False, default_factory=list
    )
    """
    The children expressions of this symbolic expression.
    """

    _parents_: list[SymbolicExpression] = field(
        init=False, repr=False, default_factory=list
    )
    """
    The parents expressions of this symbolic expression.
    """

    _parent__: SymbolicExpression | None = field(init=False, repr=False, default=None)
    """
    Internal attribute used to track the parent symbolic expression of this expression.
    """

    _expression_: SymbolicExpression = field(init=False, repr=False)
    """
    Useful when this expression is a builder that wires multiple components together to
    create the final expression.

    This defaults to Self.
    """

    _limit_: int | None = field(init=False, repr=False, default=None)
    """
    The maximum number of results to return during evaluation.
    """

    _expression_id_cache_: dict[uuid.UUID, SymbolicExpression] = field(
        init=False, repr=False, default_factory=dict, compare=False
    )
    """
    Cache of expressions by their unique identifier.
    """

    def __post_init__(self):
        self._expression_ = self

    def _get_expression_(self) -> SymbolicExpression:
        return self

    @property
    def _symbolic_expression_(self) -> SymbolicExpression:
        """
        :return: This expression, which is what it contributes as an operand.
        """
        return self

    def _assigned_variable_(self, *, attribute_type: type | None) -> SymbolicExpression:
        """
        :param attribute_type: The type of the attribute this is assigned to.
        :return: This expression, which stands for itself in the attribute's condition.
        """
        return self

    @property
    def _variable_rooted_(self) -> SymbolicExpression:
        """
        The form of this expression rooted at a variable rather than at a query.

        A chain taken from a query names the same thing as the same chain taken from the
        variable that query selects, so a reader that identifies an expression by how it
        is written has to see both in the one form.

        :return: This expression, which is no chain and so has no root to replace.
        """
        return self

    def _rerooted_on_selection_(self, *, chain: MappedVariable) -> SymbolicExpression:
        """
        :param chain: A mapping chain based on this expression.
        :return: The chain as written, since this expression selects no variable it
            could be re-rooted onto.
        """
        return chain

    def _node_for_new_position_(self) -> SymbolicExpression:
        """
        :return: The node to wire into a new tree position without corrupting this one.

        For a normal expression this is a fresh clone: it gets a new identity and none of the
        original's parents, children, or conclusions, so wiring it into a new position cannot
        overwrite the original's ``_parent_`` (which its old parent still references) nor leak
        conclusions back into it. Children are not deep-copied — only this node is cloned.

        ..note:: :class:`~krrood.entity_query_language.core.mapped_variable.MappedVariable` nodes are
            shared-identity singletons and override this to return themselves, since sharing them
            across positions is intended and safe.
        """
        clone = self.__class__.__new__(self.__class__)
        clone.__dict__.update(self.__dict__)
        clone._id_ = uuid.uuid4()
        clone._children_ = []
        clone._parents_ = []
        clone._parent__ = None
        clone._expression_ = clone
        clone._conclusions_ = set()
        return clone

    def _get_expression_by_id_(self, *, id_: uuid.UUID) -> SymbolicExpression:
        """
        Retrieve the expression with the given ID from the collection of all
        expressions.

        :param id_: The unique identifier of the expression to retrieve.
        :return: The expression with the specified ID, or raises
            NoExpressionFoundForGivenID if not found.
        """
        # Per-instance cache stored in _expression_id_cache_ so it is collected with the expression object.
        # A class-level @lru_cache would hold strong refs to `self` indefinitely, keeping
        # query trees (and their domain data) alive well beyond the query's lifetime.
        if id_ in self._expression_id_cache_:
            return self._expression_id_cache_[id_]

        # During an evaluation the tree is immutable, so resolve against the id->node index built
        # once per evaluation instead of re-scanning the whole graph on every (often failing) lookup.
        evaluation_scoped_index = self._evaluation_scoped_expression_index_()
        if evaluation_scoped_index is not None:
            if id_ in evaluation_scoped_index:
                self._expression_id_cache_[id_] = evaluation_scoped_index[id_]
                return self._expression_id_cache_[id_]
            raise NoExpressionFoundForGivenID(
                symbolic_expression=self, expression_id=id_
            )

        try:
            self._expression_id_cache_[id_] = next(
                expression
                for expression in self._all_expressions_
                if expression._id_ == id_
            )
        except StopIteration:
            raise NoExpressionFoundForGivenID(
                symbolic_expression=self, expression_id=id_
            )
        return self._expression_id_cache_[id_]

    def tolist(
        self,
        *,
        backend: QueryBackend | None = None,
        state: TermReader | None = None,
    ) -> list[T | dict[T | SymbolicExpression, T]]:
        """
        Evaluate and return the results as a list.

        :param backend: Optional query backend; forwarded to :py:meth:`evaluate`.
        :param state: Forwarded to :py:meth:`evaluate`.
        """
        return make_list(self.evaluate(backend=backend, state=state))

    def first(
        self,
        *,
        backend: QueryBackend | None = None,
        state: TermReader | None = None,
    ) -> T | dict[T | SymbolicExpression, T]:
        """
        Evaluate and return the first result of the query object descriptor.

        :param backend: Optional query backend; forwarded to :py:meth:`evaluate`.
        :param state: Forwarded to :py:meth:`evaluate`.
        :return: The first result of the query object descriptor.
        :raises StopIteration: If no results are found.
        """
        return next(self.evaluate(backend=backend, state=state))

    def evaluate(
        self,
        *,
        backend: QueryBackend | None = None,
        state: TermReader | None = None,
    ) -> Iterator[T | dict[T | SymbolicExpression, T]]:
        """
        Evaluate the query and map the results to the correct output data structure.
        This is the exposed evaluation method for users.

        :param backend: Accepted for interface uniformity with ``Query``/``Match``; the
            base symbolic-expression engine always evaluates natively and ignores this
            argument.
        :param state: What the evaluation reads the values of attributes, indexes,
            calls and predicates from; their live values when omitted.
        """
        return EvaluationContext.iterate_reading_from(
            term_reader=state, results=self._processed_results_()
        )

    def _processed_results_(self) -> Iterator[T | dict[T | SymbolicExpression, T]]:
        """
        :return: The results of a new evaluation, mapped to the output data structure
            and limited to :attr:`_limit_`.
        """
        SymbolGraph().remove_dead_instances()
        results = (self._process_result_(result=res) for res in self._true_results_())
        yield from itertools.islice(results, self._limit_)

    def _true_results_(self) -> Iterator[OperationResult]:
        """
        :return: The raw ``OperationResult`` instances of a new evaluation of this
            expression whose truth value is true, before :meth:`_process_result_` maps
            them to output values. The evaluation runs in the current evaluation
            context if one is set and no evaluation is running in it, otherwise in a
            context of its own (see :meth:`_create_new_context_and_evaluate_`).
            An expression that is not a :class:`TruthValuedExpression` records a
            selectable value rather than a truth, so its results pass through
            unfiltered regardless of that value's truthiness.
        """
        evaluation_context = get_evaluation_context()
        if evaluation_context is None or evaluation_context.has_running_evaluation:
            results = self._create_new_context_and_evaluate_()
        else:
            results = evaluation_context.iterate_as_current(
                results=self._evaluate_within_(evaluation_context=evaluation_context)
            )
        return (
            result
            for result in results
            if not isinstance(self, TruthValuedExpression) or result.is_true
        )

    def _replace_child_(
        self, *, old_child: SymbolicExpression, new_child: SymbolicExpression
    ):
        """
        Replace a child expression with a new child expression.

        Every reference this expression holds to *old_child* is replaced, since an
        expression filling several operands is one and the same operand in each of them.
        Other parents of *old_child* keep it.

        :param old_child: The old child expression.
        :param new_child: The new child expression.
        """
        if old_child is new_child:
            return
        children_ids = [child._id_ for child in self._children_]
        old_child_index = children_ids.index(old_child._id_)
        if new_child._id_ not in children_ids:
            self._children_[old_child_index] = new_child
        new_child._parent_ = self
        old_child._remove_parent_(parent=self)
        self._replace_child_field_(old_child=old_child, new_child=new_child)

    @abstractmethod
    def _replace_child_field_(
        self, *, old_child: SymbolicExpression, new_child: SymbolicExpression
    ):
        """
        Replace every child field that holds *old_child* with *new_child*.

        :param old_child: The old child expression.
        :param new_child: The new child expression.
        """
        pass

    def _remove_parent_(self, *, parent: SymbolicExpression):
        """
        Remove the parent relationship between this expression and the given parent
        expression.

        When the removed parent is the primary one, another remaining parent is promoted
        so a node that still lives elsewhere in the DAG keeps a valid primary parent.

        :param parent: The parent expression to remove.
        """
        self._parents_[:] = [
            other_parent
            for other_parent in self._parents_
            if other_parent._id_ != parent._id_
        ]
        parent._children_[:] = [
            child for child in parent._children_ if child._id_ != self._id_
        ]
        if parent is self._parent__:
            self._parent__ = self._parents_[-1] if self._parents_ else None

    def _update_children_(
        self, *children: SymbolicExpression
    ) -> tuple[SymbolicExpression, ...]:
        """
        Update multiple children expressions of this symbolic expression.

        :param children: The new children expressions. Non-``SymbolicExpression`` values
            are wrapped in ``Literal`` instances before being attached.
        :return: A tuple of the updated child expressions corresponding to the provided
            ``children`` arguments.
        """
        children = [self._as_operand_(value=child) for child in children]
        embedded_children = tuple(
            v._as_embeddable_child_(parent=self) for v in children
        )
        for child in embedded_children:
            child._parent_ = self
        return embedded_children

    @staticmethod
    def _as_operand_(*, value: Any, name: str | None = None) -> SymbolicExpression:
        """
        Read a value as the expression it contributes where an operand is expected.

        An :class:`Operand` contributes the expression it stands for, which for an
        expression is itself and for a match, which is not part of the expression graph,
        is the query it stands for. Anything else stands for nothing symbolic and is a
        literal.

        :param value: The value given where an expression is expected.
        :param name: The name to give a literal, where the operand is a named one.
        :return: The expression the value contributes.
        """
        from krrood.entity_query_language.core.variable import Literal

        if not isinstance(value, Operand):
            return Literal(_value_=value, _name__=name)
        return value._symbolic_expression_

    def _as_embeddable_child_(
        self, *, parent: SymbolicExpression
    ) -> SymbolicExpression:
        """
        :param parent: The expression about to take this expression as a child.
        :return: The node that should be stored as ``parent``'s child, defaulting to this
            expression's compiled form. Subclasses whose compiled form is mutable and shared (for
            example :class:`~krrood.entity_query_language.query.query.Query`) override this to embed
            an immutable snapshot instead.
        """
        return self._expression_

    def _ensure_children_ids_are_cached_(self, *children: SymbolicExpression) -> None:
        """
        Ensure that the IDs of the provided children expressions, and all of their own
        descendants, are cached within the current expression.

        :param children: The children expressions to cache IDs for.
        """
        for child in children:
            if child._id_ not in self._expression_id_cache_:
                self._expression_id_cache_[child._id_] = child
                self._ensure_children_ids_are_cached_(*child._children_)

    def _process_result_(self, *, result: OperationResult) -> Any:
        """
        Map the result to the correct output data structure for user usage.

        It defaults to returning the bindings as a dictionary mapping variable objects
        to their values.

        :param result: The result to be mapped.
        :return: The mapped result.
        """
        if self._id_ in result:
            return result[self._id_]
        return self._unification_of_(result=result)

    def _unification_of_(self, *, result: OperationResult) -> UnificationDict:
        """
        :param result: The result to be mapped.
        :return: The value bindings of *result*, keyed by the expression that produced
            each one.

        A truth-valued expression records the truth of an operation rather than a value
        a caller selects, so its binding is not part of the unification.
        """
        bound_expressions = (
            (self._get_expression_by_id_(id_=id_), value)
            for id_, value in result.bindings.items()
        )
        return UnificationDict(
            {
                expression: value
                for expression, value in bound_expressions
                if not isinstance(expression, TruthValuedExpression)
            }
        )

    def _result_is_false_(self, *, result: OperationResult) -> bool:
        """
        Read the truth of a result this expression produced.

        :param result: A result whose operand is this expression.
        :return: Whether the operation was not satisfied, derived from the binding this
            expression recorded: an empty collection or a falsy value is false. Having
            recorded no binding is no truth claim, and therefore not false.
        """
        if self._id_ not in result.bindings:
            return False
        binding = result.bindings[self._id_]
        return not (len(binding) > 0 if is_iterable(binding) else bool(binding))

    def _build_operation_result_with_truth_(
        self,
        *,
        truth: bool,
        bindings: Bindings,
        child_result: OperationResult | None = None,
    ) -> OperationResult:
        """
        Build a result that records *truth* as this expression's own truth value.

        :param truth: The truth value this expression concluded.
        :param bindings: The bindings to record the truth value in. Copied, so that a
            sibling evaluation branch sharing them is unaffected.
        :param child_result: The result this one was derived from, if any.
        :return: The result carrying the recorded truth value.
        """
        bindings = copy(bindings)
        bindings[self._id_] = truth
        return OperationResult(
            bindings=bindings, operand=self, previous_operation_result=child_result
        )

    def _build_undecided_result_(
        self, *, operand_result: OperationResult
    ) -> OperationResult:
        """
        :param operand_result: The result of the operands this expression has no value
            for.
        :return: A result of this expression that is neither true nor false.
        """
        return OperationResult(
            bindings=copy(operand_result.bindings),
            operand=self,
            previous_operation_result=operand_result,
            is_decided=False,
        )

    def _evaluate_(
        self,
        *,
        sources: OperationResult | None = None,
        includes_undecided: bool = False,
    ) -> Iterator[OperationResult]:
        """
        Wrapper for ``SymbolicExpression._evaluate__`` that manages evaluation context
        lifecycle.

        :param sources: The current OperationResult carrying bindings of variables, or
            None.
        :param includes_undecided: Whether to include the undecided results as well, see
            :attr:`OperationResult.is_decided`.
        :return: An iterator of OperationResult instances.
        """
        evaluation_context = get_evaluation_context()
        if evaluation_context is not None:
            yield from self._evaluate_within_(
                evaluation_context=evaluation_context,
                sources=sources,
                includes_undecided=includes_undecided,
            )
            return

        yield from self._create_new_context_and_evaluate_(
            sources=sources, includes_undecided=includes_undecided
        )

    def _create_new_context_and_evaluate_(
        self,
        *,
        sources: OperationResult | None = None,
        includes_undecided: bool = False,
    ) -> Iterator[OperationResult]:
        """
        Start a new evaluation of this expression, independent of any evaluation already
        running, such as one that reaches this call through a lazily iterated domain.

        The evaluation already running is current again whenever control returns to it.

        :param sources: The current OperationResult carrying bindings of variables, or
            None.
        :param includes_undecided: Whether to include the undecided results as well, see
            :attr:`OperationResult.is_decided`.
        :return: An iterator of OperationResult instances.
        """
        from krrood.entity_query_language.evaluation import (
            create_default_evaluation_context,
        )

        yield from self._evaluate_in_new_context_(
            evaluation_context=create_default_evaluation_context(),
            sources=sources,
            includes_undecided=includes_undecided,
        )

    def _evaluate_in_new_context_(
        self,
        *,
        evaluation_context: EvaluationContext,
        sources: OperationResult | None = None,
        includes_undecided: bool = False,
    ) -> Iterator[OperationResult]:
        """
        Start an evaluation of this expression in a context no evaluation has used yet.

        :param evaluation_context: The new context the evaluation runs in.
        :param sources: The current OperationResult carrying bindings of variables, or
            None.
        :param includes_undecided: Whether to include the undecided results as well, see
            :attr:`OperationResult.is_decided`.
        :return: An iterator of OperationResult instances.
        """
        evaluation_context.active_conditions_root.set_active_root_if_not_set(
            root=self._conditions_root_, has_condition=self._has_condition_
        )
        yield from evaluation_context.iterate_as_current(
            results=self._evaluate_within_(
                evaluation_context=evaluation_context,
                sources=sources,
                includes_undecided=includes_undecided,
            )
        )

    def _evaluate_within_(
        self,
        *,
        evaluation_context: EvaluationContext,
        sources: OperationResult | None = None,
        includes_undecided: bool = False,
    ) -> Iterator[OperationResult]:
        """
        Evaluate this expression within the given evaluation context, notifying its
        observers of every step.

        :param evaluation_context: The context of the evaluation this expression is part
            of.
        :param sources: The current OperationResult carrying bindings of variables, or
            None.
        :param includes_undecided: Whether to include the undecided results as well, see
            :attr:`OperationResult.is_decided`.
        :return: An iterator of OperationResult instances.
        """
        try:
            evaluation_context.on_evaluate_enter(expression=self, sources=sources)
            # Normalize sources: always work with an OperationResult
            previous_result = sources
            if sources is not None:
                bindings = copy(sources.bindings)
            else:
                bindings = {}
                sources = OperationResult(
                    bindings={}
                )  # empty sentinel for _evaluate__()
            if self._id_ in bindings:
                result = OperationResult(
                    bindings=bindings,
                    operand=self,
                    previous_operation_result=previous_result,
                )
                evaluation_context.on_result_yielded(expression=self, result=result)
                yield result
            else:
                for current_result in self._evaluate__(sources=sources):
                    if not (current_result.is_decided or includes_undecided):
                        continue
                    for (
                        completed_result
                    ) in self._results_with_conclusion_variables_bound_(
                        evaluation_context=evaluation_context,
                        current_result=current_result,
                    ):
                        result = self._evaluate_conclusions_and_update_bindings_(
                            current_result=completed_result
                        )
                        evaluation_context.on_result_yielded(
                            expression=self, result=result
                        )
                        yield result
        finally:
            evaluation_context.on_evaluate_exit(expression=self)

    def _results_with_conclusion_variables_bound_(
        self,
        *,
        evaluation_context: EvaluationContext,
        current_result: OperationResult,
    ) -> Iterator[OperationResult]:
        """
        :param evaluation_context: The context of the evaluation this expression is part
            of.
        :param current_result: A result of this expression.
        :return: The result once per combination of values of the variables in this
            expression's conclusions that it leaves unbound, so that a conclusion is
            reached for each of them.
        """
        unbound_variables = {
            variable._id_: variable
            for conclusion in self._conclusions_
            for variable in conclusion.variables_in_concluded_value
            if variable._id_ not in current_result.bindings
        }
        if (
            not unbound_variables
            or not evaluation_context.active_conditions_root.is_active_root(node=self)
            or current_result.is_false
        ):
            yield current_result
            return
        for completed in cartesian_product_while_passing_the_bindings_around(
            tuple(unbound_variables.values()), current_result
        ):
            result = replace(current_result, bindings=completed.bindings)
            # replace() leaves out the truth value, which is no init field.
            result._is_false_ = current_result._is_false_
            yield result

    def _evaluate_conclusions_and_update_bindings_(
        self, *, current_result: OperationResult
    ) -> OperationResult:
        """
        Update the bindings of the results by evaluating the conclusions using the
        received bindings.

        :param current_result: The current result of this expression.
        """
        # Only evaluate the conclusions at the active conditions root of the current evaluation
        # pass (i.e. after all conditions have been evaluated) and when the result truth value is
        # True. "Active" is an evaluation-scoped fact, not a structural one: a node reused as the
        # condition of more than one Filter has no single correct root, so this is resolved by
        # which evaluation is currently running (see ActiveConditionsRoot), not by the node's
        # construction history. When no evaluation context is active (this method is only ever
        # reached from inside _evaluate_'s own thread, but a caller may drive evaluation from a
        # thread that never had one set up — contextvars.ContextVar values do not propagate into a
        # plain threading.Thread), fall back to the structural check: it is the only signal left.
        evaluation_context = get_evaluation_context()
        if evaluation_context is not None:
            is_active_root = evaluation_context.active_conditions_root.is_active_root(
                node=self
            )
        else:
            is_active_root = self._conditions_root_ is self
        if not is_active_root:
            return current_result
        # Truth is only consulted where it decides something, since reading it can be
        # expensive (a bound predicate evaluates itself). The observers below apply the
        # same rule to their own work.
        if self._conclusions_ and current_result.is_true:
            for conclusion in self._conclusions_:
                current_result.bindings = next(
                    conclusion._evaluate_(sources=current_result)
                ).bindings

        if evaluation_context is not None:
            evaluation_context.on_conclusions_processed(
                expression=self,
                result=current_result,
            )
        return current_result

    def conclusions_of_type(
        self, *, conclusion_type: type[ConclusionType]
    ) -> list[ConclusionType]:
        """:return: The conclusions attached to this expression that are instances of *conclusion_type*."""
        return [
            conclusion
            for conclusion in self._conclusions_
            if isinstance(conclusion, conclusion_type)
        ]

    @abstractmethod
    def _evaluate__(
        self,
        *,
        sources: OperationResult,
    ) -> Iterator[OperationResult]:
        """
        Evaluate the symbolic expression and set the operands bindings in the result
        according to the evaluation logic of this expression.

        :param sources: The current OperationResult carrying bindings of variables.
        :return: An Iterator of OperationResult instances containing the bindings
            resulting from the evaluation of this expression.
        """
        pass

    def _contains_(self, *, expression: SymbolicExpression) -> bool:
        """
        :param expression: The expression to look for.
        :return: Whether this expression is that one or reaches it as a descendant.
        """
        return expression is self or any(
            descendant is expression for descendant in self._descendants_
        )

    def _parent_outside_(
        self, *, branch: SymbolicExpression
    ) -> SymbolicExpression | None:
        """
        The parent by which the surrounding graph reaches this expression, ignoring any
        that lies inside *branch*.

        Reading an attribute answers with the same node every time, so a node can be one
        rule's whole condition and, at once, part of what another rule's condition is
        written over. A parent inside *branch* is then the second of those rather than
        the edge the surrounding graph holds this node by, and re-pointing it would make
        *branch* hold what holds it.

        :param branch: The branch about to be spliced in beside this expression.
        :return: That parent, or ``None`` when nothing outside *branch* holds this
            expression.
        """
        if self._parent_ is not None and not branch._contains_(
            expression=self._parent_
        ):
            return self._parent_
        return next(
            (
                parent
                for parent in self._parents_
                if not branch._contains_(expression=parent)
            ),
            None,
        )

    def _has_parent_(self, *, expression: SymbolicExpression) -> bool:
        """
        :param expression: The expression to look for among this expression's parents.
        :return: Whether the given expression is one of this expression's parents.
        """
        return expression._id_ in [parent._id_ for parent in self._parents_]

    @property
    def _parent_(self) -> SymbolicExpression | None:
        """
        :return: The parent symbolic expression of this expression.
        """
        return self._parent__

    @_parent_.setter
    def _parent_(self, value: SymbolicExpression | None):
        """
        Set the parent symbolic expression of this expression.

        :param value: The new parent symbolic expression of this expression.
        """
        if value is self:
            return

        if value is None:
            if self._parent__ is not None:
                self._remove_parent_(parent=self._parent__)
            return

        if not self._has_parent_(expression=value):
            self._parents_.append(value)
            value._ensure_children_ids_are_cached_(self)

        if self._id_ not in [v._id_ for v in value._children_]:
            value._children_.append(self)

        # Keep the first structural parent as the primary one: a node reused as an operand
        # elsewhere in the DAG records the extra parent above but must not have its primary
        # parent hijacked. Structural re-parenting removes the old parent first (see
        # ``_replace_child_``), so the promotion in ``_remove_parent_`` re-establishes the primary.
        if self._parent__ is None:
            self._parent__ = value

    @property
    def _filter_condition_(self) -> SymbolicExpression | None:
        """
        :return: The condition of the first ``Filter`` in this expression's graph, or
            ``None`` when no ``Filter`` gates it.
        """
        return next(
            (
                expression.condition
                for expression in self._all_expressions_
                if isinstance(expression, Filter)
            ),
            None,
        )

    @property
    def _conditions_root_(self) -> SymbolicExpression:
        """
        :return: The condition gating this expression, or the root of its graph when no
            ``Filter`` gates it.
        """
        filter_condition = self._filter_condition_
        if filter_condition is None:
            return self._root_
        return filter_condition

    @property
    def _has_condition_(self) -> bool:
        """
        :return: Whether a ``Filter`` gates this expression, i.e. whether
            :attr:`_conditions_root_` came from one rather than falling back to
            :attr:`_root_`.
        """
        return self._filter_condition_ is not None

    @property
    def _root_(self) -> SymbolicExpression:
        """
        :return: The root of the symbolic expression tree.
        """
        expression = self
        while expression._parent_ is not None:
            expression = expression._parent_
        return expression

    @property
    def _evaluation_root_query_(self) -> SymbolicExpression:
        """
        :return: The root of the query currently evaluating this expression, or
            :attr:`_root_` when no evaluation is active.
        """
        evaluation_context = get_evaluation_context()
        if (
            evaluation_context is None
            or evaluation_context.outermost_query.node is None
        ):
            return self._root_
        return evaluation_context.outermost_query.node

    @property
    def _root_query_(self) -> Query | None:
        """
        :return: The root query of the symbolic expression tree, or None if no query found.
        """
        from krrood.entity_query_language.query.query import Query

        for expression in self._all_expressions_:
            if isinstance(expression, Query):
                return expression
        return None

    @property
    @abstractmethod
    def _name_(self) -> str:
        """
        :return: The name of this symbolic expression.
        """
        pass

    @property
    def _all_expressions_(self) -> Iterator[SymbolicExpression]:
        """
        :return: All nodes in the symbolic expression tree.
        """
        yield self._root_
        yield from self._root_._descendants_

    def _evaluation_scoped_expression_index_(
        self,
    ) -> weakref.WeakValueDictionary[uuid.UUID, SymbolicExpression] | None:
        """
        :return: An ``id -> node`` index of the whole tree, built once per evaluation, or ``None``
            when called outside an active evaluation.

        The tree is immutable while it is being evaluated, so the index is memoized on the evaluation
        context (keyed by the tree root) and reused for every id lookup instead of re-scanning. The
        values are held weakly so that a context outliving the evaluation cannot pin the tree or its
        variables' domains; during the evaluation every node is kept alive by the tree itself.
        """
        evaluation_context = get_evaluation_context()
        if evaluation_context is None:
            return None
        cache_key = self._root_._id_
        cache = evaluation_context.expression_index_cache
        if cache_key not in cache:
            cache[cache_key] = weakref.WeakValueDictionary(
                {expression._id_: expression for expression in self._all_expressions_}
            )
        return cache[cache_key]

    @property
    def _descendants_(self) -> Iterator[SymbolicExpression]:
        """
        :return: All descendants of this symbolic expression in children first, then depth-first by subtree order.

        A node reachable by more than one path (the expression graph is a DAG once conditions
        share variables, and rule trees share whole subtrees) is yielded only on its first visit.
        Without this a naive walk revisits shared subtrees once per path, which compounds into an
        exponential traversal on deep rule trees.

        Does not recurse into ``ResultQuantifier`` children so that inner query
        subtrees remain isolated from outer query traversals (that isolation is
        provided by :class:`~krrood.entity_query_language.query.query.Query`'s own
        ``_descendants_`` override).
        """
        yield from self._iter_descendants_(visited_ids=set())

    def _subtree_expressions_with_ids_(
        self, *, ids: Collection[uuid.UUID]
    ) -> set[SymbolicExpression]:
        """
        :param ids: The identifiers to look for.
        :return: This expression and its descendants whose identifier is in *ids*.
        """
        return {
            expression
            for expression in itertools.chain([self], self._descendants_)
            if expression._id_ in ids
        }

    def _iter_descendants_(
        self, *, visited_ids: set[uuid.UUID]
    ) -> Iterator[SymbolicExpression]:
        """
        Yield descendants once each, tracking already-seen ``_id_`` values across the
        recursion.

        :param visited_ids: The identifiers of nodes already yielded, shared across the
            whole walk.
        """
        fresh_children = [
            child for child in self._children_ if child._id_ not in visited_ids
        ]
        for child in fresh_children:
            visited_ids.add(child._id_)
        yield from fresh_children
        for child in fresh_children:
            yield from child._iter_descendants_(visited_ids=visited_ids)

    def _subtree_contains_(self, *, expression_type: type[SymbolicExpression]) -> bool:
        """
        :return: Whether this expression's subtree contains a descendant of the given type.

        Whether a subtree contains a node of some type is a structural fact that is constant for the
        duration of an evaluation, so within an active evaluation the boolean answer is memoized on
        the evaluation context to avoid re-walking the subtree on every evaluation step (this is a
        hot path: every comparator evaluation checks for a ``The`` quantifier). Only the boolean is
        cached, never an expression, so the cache cannot outlive-pin the tree or its domains.
        """
        evaluation_context = get_evaluation_context()
        if evaluation_context is None:
            return self._compute_subtree_contains_(expression_type=expression_type)
        cache_key = (self._id_, expression_type)
        cache = evaluation_context.subtree_containment_cache
        if cache_key not in cache:
            cache[cache_key] = self._compute_subtree_contains_(
                expression_type=expression_type
            )
        return cache[cache_key]

    def _compute_subtree_contains_(
        self, *, expression_type: type[SymbolicExpression]
    ) -> bool:
        """
        :return: Whether this expression's subtree contains a descendant of the given type, computed
            by walking the subtree.
        """
        return any(
            isinstance(descendant, expression_type) for descendant in self._descendants_
        )

    @classmethod
    def _current_parent_in_context_stack_(cls) -> SymbolicExpression | None:
        """
        :return: The current parent symbolic expression in the enclosing context of the ``with`` statement. Used when
        making rule trees.
        """
        innermost_context = cls._innermost_rule_tree_context_()
        if innermost_context is None:
            return None
        return innermost_context.condition

    @classmethod
    def _innermost_rule_tree_context_(cls) -> RuleTreeContext | None:
        """
        :return: The context of the innermost enclosing ``with`` statement, or ``None``
            outside any.
        """
        if not cls._symbolic_expression_stack_:
            return None
        return cls._symbolic_expression_stack_[-1]

    @classmethod
    def _rule_tree_context_anchored_on_(
        cls, *, condition: SymbolicExpression
    ) -> RuleTreeContext | None:
        """
        :param condition: The condition an edit is about to be made relative to.
        :return: The context of the innermost enclosing ``with`` statement that anchors on
            the given condition, or ``None`` when no enclosing statement does.
        """
        return next(
            (
                context
                for context in reversed(cls._symbolic_expression_stack_)
                if context.condition._id_ == condition._id_
            ),
            None,
        )

    def _rule_tree_context_(self) -> RuleTreeContext:
        """
        :return: This expression paired with the parent edge the enclosing rule tree
            reaches it by.

        The enclosing block's own owning parent is the node a rule-tree edit just created
        to hold this expression, so it is this expression's owning parent too whenever
        this expression is the branch that edit introduced. Otherwise there is no asking
        branch to speak of and the structural parent stands in.
        """
        enclosing_context = self._innermost_rule_tree_context_()
        enclosing_parent = (
            enclosing_context.owning_parent if enclosing_context is not None else None
        )
        if enclosing_parent is None or not self._has_parent_(
            expression=enclosing_parent
        ):
            return RuleTreeContext(condition=self, owning_parent=self._parent_)
        return RuleTreeContext(condition=self, owning_parent=enclosing_parent)

    @property
    def _unique_variables_(self) -> set[Variable]:
        """
        :return: Set of unique variables in this symbolic expression.
        """
        return make_set(self._all_variable_instances_)

    @property
    def _all_variable_instances_(self) -> list[Variable]:
        """
        Get the leaf instances of the symbolic expression.

        This is useful for accessing the leaves of the symbolic expression tree.
        """
        from krrood.entity_query_language.core.variable import Variable

        return [c for c in self._children_ if isinstance(c, Variable)]

    @property
    def _leaves_(self) -> Iterator[SymbolicExpression]:
        """
        Get the leaf instances of the symbolic expression.

        This is useful for accessing the leaves of the symbolic expression tree.
        """
        if len(self._children_) == 0:
            yield self
        for child in self._children_:
            yield from child._leaves_

    def _invert_(self):
        """
        Invert the symbolic expression.
        """
        from krrood.entity_query_language.operators.core_logical_operators import Not

        return Not(_child_=self)

    def _values_stated_by_pattern_(self, *, pattern: Match) -> list[Any]:
        """
        :param pattern: A pattern whose matched instance this expression reaches a part
            of.
        :return: The values the pattern states for that part, a collection as one
            value; none for an expression that reaches no part by itself.
        """
        return []

    def __enter__(self) -> Self:
        """
        Enter a context where this symbolic expression is the current parent symbolic
        expression.

        This updates the current parent symbolic expression, the context stack and
        returns this expression.
        """
        SymbolicExpression._symbolic_expression_stack_.append(
            self._rule_tree_context_()
        )
        return self

    def __exit__(self, *args):
        """
        Exit the context and remove this symbolic expression from the context stack.
        """
        SymbolicExpression._symbolic_expression_stack_.pop()

    def __hash__(self):
        return hash(self._id_)

    def __repr__(self):
        return self._name_


@dataclass(kw_only=True, eq=False, repr=False)
class UnaryExpression(SymbolicExpression, ABC):
    """
    A unary expression is a symbolic expression that takes a single argument (i.e., has
    a single child expression).

    The results of the child expression are the inputs to this expression.
    """

    _child_: SymbolicExpression
    """
    The child expression of this symbolic expression.
    """

    def __post_init__(self):
        super().__post_init__()
        self._child_ = self._update_children_(self._child_)[0]

    def _replace_child_field_(
        self, *, old_child: SymbolicExpression, new_child: SymbolicExpression
    ):
        if self._child_._id_ == old_child._id_:
            self._child_ = new_child

    @property
    def _name_(self) -> str:
        return self.__class__.__name__


@dataclass(kw_only=True, eq=False, repr=False)
class MultiArityExpression(SymbolicExpression, ABC):
    """
    A multi-arity expression is a symbolic expression that takes multiple arguments
    (i.e., has multiple child expressions).
    """

    _operation_children_: tuple[SymbolicExpression, ...] = field(default_factory=tuple)
    """
    The children expressions of this symbolic expression.
    """

    def __post_init__(self):
        super().__post_init__()
        self.update_children(*self._operation_children_)

    def _replace_child_field_(
        self, *, old_child: SymbolicExpression, new_child: SymbolicExpression
    ):
        self._operation_children_ = tuple(
            new_child if child._id_ == old_child._id_ else child
            for child in self._operation_children_
        )

    def update_children(self, *children: SymbolicExpression) -> None:
        self._operation_children_ = self._update_children_(*children)

    @property
    def _name_(self) -> str:
        return self.__class__.__name__


@dataclass(kw_only=True, eq=False, repr=False)
class BinaryExpression(SymbolicExpression, ABC):
    """
    A base class for binary operators that can be used to combine symbolic expressions.
    """

    left: SymbolicExpression
    """
    The left operand of the binary operator.
    """

    right: SymbolicExpression
    """
    The right operand of the binary operator.
    """

    def __post_init__(self):
        super().__post_init__()
        self.left, self.right = self._update_children_(self.left, self.right)

    def _replace_child_field_(
        self, *, old_child: SymbolicExpression, new_child: SymbolicExpression
    ):
        if self.left._id_ == old_child._id_:
            self.left = new_child
        if self.right._id_ == old_child._id_:
            self.right = new_child

    def _is_equality_literal_comparator_or_conjunction_(self) -> bool:
        """
        :return: Whether this expression is an equality literal comparator (see
            :meth:`_is_equality_literal_comparator_`), or several such comparators
            combined with
            :class:`~krrood.entity_query_language.operators.core_logical_operators.AND`.

        Callers on an expression that might not be a :class:`BinaryExpression` at all
        (a bare variable, a :class:`~....operators.core_logical_operators.Not`, ...)
        must check ``isinstance(expression, BinaryExpression)`` themselves first --
        this method only handles the two binary-expression shapes it is defined for.
        """
        # Local import: core_logical_operators.py imports this module, so a
        # module-level import of AND here would be circular.
        from krrood.entity_query_language.operators.core_logical_operators import AND

        if isinstance(self, AND):
            for operand in (self.left, self.right):
                if (
                    not isinstance(operand, BinaryExpression)
                    or not operand._is_equality_literal_comparator_or_conjunction_()
                ):
                    return False
            return True
        return self._is_equality_literal_comparator_()

    def _is_equality_literal_comparator_(self) -> bool:
        """
        :return: Whether this expression is exactly ``attribute == value`` for a
            single concrete value -- the shape a causal effect condition requires:
            you can ask what causes an attribute to equal a value, not what causes
            it to satisfy an inequality, to be left unconstrained (``Ellipsis``), or
            to fall within a set of values (a list/set/tuple), since a set
            membership is not a single point intervention.
        """
        if not self._is_literal_comparator_():
            return False
        if self.operation is not operator.eq:
            return False
        value = self.right._value_
        if isinstance(value, EllipsisType):
            return False
        return not isinstance(value, CollectionKind.ELEMENT_SEQUENCE.value)

    def _is_literal_comparator_(self) -> bool:
        """
        :return: Whether this expression compares a mapped variable against a
            literal (e.g. ``attribute == value``), as opposed to, for example, a
            comparison between two attributes.
        """
        # Local imports: comparator.py, mapped_variable.py and variable.py each
        # import this module, so module-level imports of them here would be circular.
        from krrood.entity_query_language.operators.comparator import Comparator
        from krrood.entity_query_language.core.mapped_variable import MappedVariable
        from krrood.entity_query_language.core.variable import Literal

        if not isinstance(self, Comparator):
            return False
        if not isinstance(self.left, MappedVariable):
            return False
        if not isinstance(self.right, Literal):
            return False
        return True


@dataclass(kw_only=True, eq=False, repr=False)
class TruthValuedExpression(SymbolicExpression, ABC):
    """
    An expression whose own binding is the truth of an operation rather than a value a
    caller can select.

    Truth and value share one binding per expression, so an expression that concludes a
    truth (a logical operator, a quantifier, a rule-tree selector) has no separate value
    to report, and one that produces a value (a variable, an aggregator, a query) makes
    no truth claim of its own outside a condition.
    """

    def _process_result_(self, *, result: OperationResult) -> UnificationDict:
        """
        Map the result to the bindings it carries.

        :param result: The result to be mapped.
        :return: Every binding of *result*, since this expression's own binding holds a
            truth value rather than a selectable one.
        """
        return self._unification_of_(result=result)


@dataclass(kw_only=True, eq=False, repr=False)
class TruthValueOperator(SymbolicExpression, ABC):
    """
    An abstract superclass for operators that work with truth values of operations, thus
    requiring its children expressions to update their truth value when yielding
    results.
    """

    @property
    def _distinguishes_false_from_undecided_(self) -> bool:
        """
        :return: Whether a false child and an undecided child can lead to different
            results of the query.
        """
        return True

    def _evaluate_child_as_condition_(
        self,
        *,
        child: SymbolicExpression,
        sources: OperationResult | None,
        includes_undecided: bool = False,
    ) -> Iterator[OperationResult]:
        """
        Evaluate ``child`` in a truth-value context.

        A child that bound a value is re-emitted as a fresh result, since the observers
        only fill in records that are still unset and would otherwise carry those of a
        nested evaluation outwards.

        :param child: The child expression to evaluate in a truth-value context.
        :param sources: The current OperationResult carrying bindings, or None.
        :param includes_undecided: Whether to include the undecided results as well, see
            :attr:`OperationResult.is_decided`.
        :return: An iterator of the child's results.
        """
        evaluation_context = get_evaluation_context()
        if evaluation_context is not None:
            evaluation_context.truth_value_operator_children.record(
                expression_id=child._id_
            )
        for result in child._evaluate_(
            sources=sources, includes_undecided=includes_undecided
        ):
            if result.has_value:
                yield result._as_fresh_observation_()
            else:
                yield result


@dataclass(kw_only=True, eq=False, repr=False)
class ComputedFromOperands(SymbolicExpression, ABC):
    """
    An expression that computes its values from the values of its operands.

    It is undecided wherever one of its operands is, and wherever it has no value for
    the values of its operands.
    """

    def _evaluate__(self, *, sources: OperationResult) -> Iterator[OperationResult]:
        for operands_result in self._evaluate_operands_(sources=sources):
            has_value = False
            if operands_result.is_decided:
                for result in self._compute_results_(
                    operands_result=operands_result, sources=sources
                ):
                    has_value = True
                    yield result
            if not has_value:
                yield self._build_undecided_result_(operand_result=operands_result)

    @abstractmethod
    def _evaluate_operands_(
        self, *, sources: OperationResult
    ) -> Iterator[OperationResult]:
        """
        :param sources: The current bindings.
        :return: A result for every combination of values of the operands, and an
            undecided one wherever an operand is undecided.
        """

    @abstractmethod
    def _compute_results_(
        self, *, operands_result: OperationResult, sources: OperationResult
    ) -> Iterable[OperationResult]:
        """
        :param operands_result: A result that binds a value of every operand.
        :param sources: The bindings the operands were evaluated with.
        :return: The results of this expression for those values; none if it has no
            value for them.
        """


@dataclass(kw_only=True, eq=False, repr=False)
class DerivedExpression(SymbolicExpression, ABC):
    """
    A symbolic expression that has its results derived from another symbolic expression,
    and thus it's value is the value of the child expression.

    For example, filter expressions just filter the results of their children but they
    do not produce a new value of their own, thus they do not have a binding that
    belongs to them specifically in the result bindings dictionary.
    """

    @property
    @abstractmethod
    def _original_expression_(self) -> SymbolicExpression:
        """
        The original expression from which this expression is derived.
        """
        ...

    def _process_result_(self, *, result: OperationResult) -> Any:
        return self._original_expression_._process_result_(result=result)


@dataclass(kw_only=True, eq=False, repr=False)
class Filter(DerivedExpression, TruthValueOperator, ABC):
    """
    Data source that evaluates the truth value for each data point according to a
    condition expression and filters out the data points that do not satisfy the
    condition.
    """

    @property
    def _distinguishes_false_from_undecided_(self) -> bool:
        """
        Overrides :attr:`TruthValueOperator._distinguishes_false_from_undecided_`: only
        what is true passes a filter.
        """
        return False

    @property
    def _original_expression_(self) -> SymbolicExpression:
        return self.condition

    @property
    @abstractmethod
    def condition(self) -> SymbolicExpression:
        """
        The conditions expression that generates the valid bindings that satisfy the
        constraints.
        """
        ...

    @property
    def _name_(self):
        return self.__class__.__name__


@dataclass(kw_only=True)
class OperationResult:
    """
    A data structure that carries information about the result of an operation in EQL.
    """

    bindings: Bindings
    """
    The bindings resulting from the operation, mapping variable IDs to their values.
    """

    operand: SymbolicExpression | None = None
    """
    The operand that produced the result.
    """

    previous_operation_result: OperationResult | None = None
    """
    The result of the operation that was evaluated before this one.
    """

    satisfied_condition_ids: OrderedSet[UUID] | None = None
    """
    A set of UUIDs of condition expressions in the condition tree that were satisfied (truth value = True)
    during this evaluation. Populated at the conditions root after all conditions have been evaluated.
    Only set when the overall condition result is True.
    """

    evaluated_expression_ids: OrderedSet[UUID] | None = None
    """
    A snapshot of the cumulative set of expression IDs evaluated so far during this
    evaluation pass, populated by the
    :class:`~krrood.entity_query_language.evaluation.EvaluationTracker` observer.

    Unlike
    ``satisfied_condition_ids``, this is populated on every yielded result, not only at the conditions root.
    """

    is_decided: bool = True
    """
    Whether the operand has a value for the bound objects. An undecided result is
    neither true nor false, such as that of a condition on ``menu.courses[1]`` for a
    menu of one course.
    """

    _is_false_: bool | None = field(default=None, init=False, repr=False)
    """
    The truth read from the operand, once it has been read. See :attr:`is_false`.
    """

    @property
    def result_chain(self) -> list[OperationResult]:
        """
        :return: The results this one was derived from, earliest first, ending with this
            one.
        """
        chain: list[OperationResult] = []
        seen: set[int] = set()
        result: OperationResult | None = self
        while result is not None and id(result) not in seen:
            seen.add(id(result))
            chain.append(result)
            result = result.previous_operation_result
        return chain[::-1]

    @property
    def all_bindings(self) -> Bindings:
        """
        :return: All the bindings from all the evaluated operations until this one, including this one.
        """
        combined: Bindings = {}
        for result in self.result_chain:
            combined.update(result.bindings)  # later results (closer to self) win
        return combined

    @property
    def has_value(self) -> bool:
        return self.operand is not None and self.operand._id_ in self.bindings

    def _as_fresh_observation_(self) -> OperationResult:
        """
        :return: An equivalent result that no observer has recorded anything on yet.

        The same operand and bindings, so the truth already read from them carries over
        rather than being read again, while the records the observers fill in start
        empty — this evaluation is a new one to them.
        """
        fresh_observation = OperationResult(
            bindings=self.bindings,
            operand=self.operand,
            previous_operation_result=self.previous_operation_result,
        )
        fresh_observation._is_false_ = self._is_false_
        return fresh_observation

    @property
    def is_false(self) -> bool:
        """
        Whether the operation was not satisfied. An undecided result is not satisfied
        either.

        ..note:: The truth is read from the operand once and kept, since reading it can
            run a whole predicate.
        """
        if not self.is_decided:
            return True
        if self._is_false_ is None:
            self._is_false_ = (
                self.operand is not None and self.operand._result_is_false_(result=self)
            )
        return self._is_false_

    @property
    def is_true(self) -> bool:
        return not self.is_false

    @property
    def truth(self) -> bool | None:
        """
        Whether the operation was satisfied; none if it is undecided.
        """
        return self.is_true if self.is_decided else None

    @property
    def value(self) -> Any:
        """
        The value of the operation result, retrieved from the bindings using the
        operand's ID.

        :raises: KeyError if the operand is not found in the bindings.
        """
        if self.operand is None:
            raise ValueError("Cannot get value: operand is None")
        return self.operand._process_result_(result=self)

    def __contains__(self, item):
        return item in self.bindings

    def __getitem__(self, item):
        return self.bindings[item]

    def __setitem__(self, key, value):
        self.bindings[key] = value

    def update(self, *, other: Bindings | OperationResult):
        if isinstance(other, OperationResult):
            self.bindings.update(other.bindings)
        else:
            self.bindings.update(other)
        return self

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        """
        :return: Whether both results bind the same values to the same operands and have
            the same truth.
        """
        return (
            self.bindings == other.bindings
            and self.is_true == other.is_true
            and self.is_decided == other.is_decided
            and self.operand == other.operand
            and self.previous_operation_result == other.previous_operation_result
        )


@dataclass(kw_only=True, eq=False)
class ProbabilisticOperationResult(Role[OperationResult]):
    """
    An operation result whose bindings a probabilistic model assigns a likelihood to.
    """

    log_likelihood: float
    """
    The natural logarithm of the likelihood of the bindings under the model.
    """


class UnificationDict(UserDict):
    """
    A dictionary which maps all expressions that are on a single variable to the
    original variable id.
    """

    def __getitem__(self, key: Selectable[T]) -> T:
        """
        :param key: The expression whose bound value to read, or something standing for
            one - a match, which is read as the query it selects.
        :return: The value bound to that expression in this row.
        """
        key = self._id_expression_map_[SymbolicExpression._as_operand_(value=key)._id_]
        return super().__getitem__(key)

    @cached_property
    def _id_expression_map_(self) -> dict[uuid.UUID, Selectable[T]]:
        return {key._id_: key for key in self.data.keys()}


@dataclass(kw_only=True, eq=False, repr=False)
class Selectable(SymbolicExpression, Generic[T], ABC):
    _var_: Selectable[T] = field(init=False, default=None)
    """
    A variable that is used if the child class to this class want to provide a variable
    to be tracked other than itself, this is specially useful for child classes that
    holds a variable instead of being a variable and want to delegate the variable
    behaviour to the variable it has instead.

    For example, this is the case for queries and derived references that operate on a
    single selected variable.
    """

    _type_: type[T] = field(init=False, default=None)
    """
    The type of the selectable.
    """

    def __post_init__(self):
        super().__post_init__()
        if self._type_ is None:
            self._type_ = self._type__

    def _build_operation_result_(
        self,
        *,
        bindings: Bindings,
        child_result: OperationResult | None = None,
    ) -> OperationResult:
        """
        Build an OperationResult instance for this binding.

        :param bindings: The bindings of the result, already carrying this expression's
            own value.
        :param child_result: The result of the child operation, if any.
        :return: The OperationResult instance.
        """
        return OperationResult(
            bindings=bindings, operand=self, previous_operation_result=child_result
        )

    @cached_property
    def _type__(self):
        return (
            self._var_._type_
            if self._var_ is not None and self._var_ is not self
            else None
        )

    def _process_result_(self, *, result: OperationResult) -> T:
        """
        Map the result to the correct output data structure for user usage.

        :param result: The result to be mapped.
        :return: The mapped result.
        """
        return result[self._id_]

    @cached_property
    def _name_(self):
        if self._type_:
            return self._type_.__name__
        return self.__class__.__name__
