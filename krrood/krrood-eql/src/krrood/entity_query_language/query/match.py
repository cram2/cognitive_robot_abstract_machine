"""
Pattern-matching helpers for the Entity Query Language.

This module provides high-level match abstractions that build symbolic expressions for
variables and attributes from concise, readable matching syntax.

The match classes keep their own noun state in underscore-wrapped names (``_type_``,
``_variable_``, ...), following the convention of
:class:`~krrood.entity_query_language.core.mapped_variable.CanBehaveLikeAVariable`: the
public attribute namespace of a :class:`Match` belongs to the matched class, whose
fields are reachable directly as symbolic attributes.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import inspect
import uuid
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from inspect import isclass
from typing_extensions import (
    Callable,
    Generic,
    TYPE_CHECKING,
    Self,
    Iterator,
    Iterable,
    Any,
    Collection,
    get_args,
    get_origin,
)

import rustworkx as rx

from krrood.class_diagrams.collection_kind import CollectionKind
from krrood.class_diagrams.utils import get_type_hints_of_object
from krrood.entity_query_language.core.base_expressions import (
    Bindings,
    HasExpression,
    MatchAssignedValue,
    OperationResult,
    Selectable,
    SymbolicExpression,
)
from krrood.entity_query_language.operators.causal import (
    CausalRoleMarker,
    Cause,
    CausesEffect,
)
from krrood.entity_query_language.core.helpers import _resolve_domain
from krrood.entity_query_language.core.mapped_variable import (
    Attribute,
    CanBehaveLikeAVariable,
    HasSymbolicOperations,
)
from krrood.entity_query_language.core.variable import Literal, DomainType, Variable
from krrood.entity_query_language.evaluable import Evaluable
from krrood.entity_query_language.exceptions import (
    CalledMatchAfterResolution,
    CalledMatchMultipleTimes,
    MatchTypeCannotBeDetermined,
    MisplacedEllipsis,
    PositionalArgumentsInMatchPattern,
    SequencePatternForUnorderedCollection,
    RequiredFieldsFormACycle,
    NoAttributeWithAccessPathName,
    StatedElementsBetweenEllipsesInPattern,
    UnboundPatternVariable,
)
from krrood.entity_query_language.operators.logical_quantifiers import Exists
from krrood.entity_query_language.operators.core_logical_operators import (
    AND,
    chained_logic,
)
from krrood.entity_query_language.predicate import HasType, Length
from krrood.entity_query_language.query.quantifiers import An, ResultQuantifier
from krrood.entity_query_language.query.query import MatchedEntity
from krrood.entity_query_language.query.query_modifiers import HasQueryModifiers
from krrood.entity_query_language.utils import T
from krrood.patterns.factory_and_kwargs import HasFactoryAndKwargs
from krrood.class_diagrams.call_signature import CallSignature
from krrood.rustworkx_utils.rxnode import RWXNode
from krrood.entity_query_language.class_diagram_lookup import (
    get_field_type_endpoint,
    get_wrapped_field,
)
from krrood.entity_query_language.query.unstated_fields import (
    UnstatedField,
    UnstatedFieldTreatment,
)

if TYPE_CHECKING:
    from sortedcontainers import SortedSet

    from krrood.entity_query_language.factories import ConditionType
    from krrood.entity_query_language.query.unstated_field_generation import (
        UnstatedFieldGeneration,
    )
    from krrood.entity_query_language.query.query import Entity, Query


@dataclass(kw_only=True)
class AbstractMatchExpression(MatchAssignedValue, Generic[T], ABC):
    """
    Abstract base class for constructing and handling a match expression.

    This class is intended to provide a framework for defining and managing match
    expressions, which are used to structural pattern matching in the form of nested
    match expressions with keyword arguments.
    """

    _declared_type_: type[T] | None = field(default=None, kw_only=True)
    """
    The matched type as explicitly given (or inferred from the factory); ``None`` until
    known.
    """

    _variable_: Variable[T] | None = field(default=None, kw_only=True)
    """
    The created variable from the type and keyword arguments.
    """

    _conditions_: list[ConditionType] = field(init=False, default_factory=list)
    """
    The conditions that define the match.
    """

    _parent_: AbstractMatchExpression | None = field(init=False, default=None)
    """
    The parent match if this is a nested match.
    """

    _resolved_: bool = field(init=False, default=False)
    """
    Whether the match is resolved or not.
    """

    _id_: uuid.UUID = field(init=False, default_factory=uuid.uuid4)
    """
    The unique identifier of the match expression.
    """

    _children_: list[AttributeMatch] = field(init=False, default_factory=list)
    """
    The child matches of this match expression.
    """

    @property
    @abstractmethod
    def _symbolic_expression_(self) -> CanBehaveLikeAVariable[T] | T:
        """
        :return: The expression this match expression stands for, on which every symbolic
            operation written on it is built.
        """
        ...

    def _as_assigned_variable_(
        self, *, attribute_type: type | None
    ) -> Variable[T] | None:
        """
        :param attribute_type: The type of the attribute this match is assigned to.
        :return: The variable this match creates, which the attribute's value is bound to.
        """
        return self._variable_

    def resolve(self, **kwargs: Any) -> Self:
        """
        Resolve the match by creating the variable and conditions expressions.
        """
        if self._resolved_:
            return self
        self._resolve(**kwargs)
        self._resolved_ = True
        return self

    @abstractmethod
    def _resolve(self, **kwargs: Any) -> None:
        """
        This method serves as an abstract definition to be implemented by subclasses,
        aimed at handling specific resolution logic for the derived class.

        Subclasses take the arguments of :meth:`resolve` as keywords.
        """
        ...

    @property
    @abstractmethod
    def _name_(self) -> str: ...

    @property
    def _type_(self) -> type[T] | None:
        """
        If the declared type is available return it, else if the variable is available
        return its type, else return None.
        """
        if self._declared_type_ is not None:
            return self._declared_type_
        if self._variable_ is None:
            return None
        return self._variable_._type_

    @property
    def _root_(self) -> Match:
        """
        :return: The root match expression.
        """
        parent = self
        while parent._parent_ is not None:
            parent = parent._parent_
        return parent

    def __eq__(self, other):
        return hash(self) == hash(other)

    def __hash__(self):
        return hash(self._id_)

    @property
    def _descendants_(self) -> Iterator[AbstractMatchExpression]:
        """
        :return: All descendants of this expression in breadth first order
        """
        queue = deque(self._children_)
        while queue:
            node = queue.popleft()
            yield node
            queue.extend(node._children_)

    @property
    def _matches_with_variables_(self) -> Iterator[AttributeMatch]:
        """
        :return: All attribute matches where the assigned variable is a variable, or
            where the pattern assigns an expression derived from one, such as its
            attribute or its flattened values. These matches are typically the leaves of
            a match expression.
        """
        self.resolve()
        for expression in self._descendants_:
            if isinstance(expression.assigned_variable, Variable) or isinstance(
                expression.assigned_value, CanBehaveLikeAVariable
            ):
                yield expression


@dataclass(kw_only=True, eq=False)
class Match(
    Evaluable,
    HasQueryModifiers[T],
    HasSymbolicOperations[T],
    AbstractMatchExpression[T],
    HasFactoryAndKwargs[T],
    HasExpression,
):
    """
    Construct a query that looks for the pattern provided by the type and the keyword arguments.
    Example usage where we look for an object of type Drawer with body of type Body that has the name"drawer_1":
        >>> @dataclass
        >>> class Body:
        >>>     name: str
        >>> @dataclass
        >>> class Drawer:
        >>>     body: Body
        >>> drawer = a(Drawer)(body=a(Body)(name="drawer_1")).from_(domain=world.views)

    A match reads like an instance of the matched class - ``drawer.body`` is the ``body``
    of the query the match stands for - and like a query, whose modifiers return the
    match.

    .. warning::
        Match can take a factory as a mean to construct `T`. If the keyword argument names of the match are not
        available in the class itself, the variables reffered to in the `where` conditions will not align with the
        variables from the factory. It is strongly recommended to have the names of the factory available in the class,
        either as field or as property.
        Dataclass-generated `__init__` never have this problem unless `InitVar` is used.
    """

    _expression: Query = field(init=False, default=None)
    """
    Cache for the expression (the actual EQL query) as soon as it has been calculated.

    This is needed to apply where conditions directly to the match instance.
    """

    _where_conditions_: list[ConditionType] = field(init=False, default_factory=list)
    """
    A list of all conditions that have been applied to this instance using the
    `where` method.
    """

    _has_been_called: bool = field(init=False, default=False)
    """
    Flag indicating whether the match instance has been called with keyword arguments.
    """

    _unstated_field_treatment_: UnstatedFieldTreatment | None = field(
        init=False, default=None
    )
    """
    The treatment of unstated fields the pattern's fields were generated under; ``None``
    while they were not generated.
    """

    _generated_field_names_: set[str] = field(init=False, default_factory=set)
    """
    The names of the fields stated for the pattern to be generated.
    """

    _fields_asked_for_: set[str] = field(init=False, default_factory=set)
    """
    The names of the optional fields the pattern states as ``...``: any value for a
    selective backend, always generated by a generative one.
    """

    _quantifier_type_: type[ResultQuantifier] = field(init=False, default=An)
    """
    The result quantifier applied when this match is materialized into a runnable query.

    Defaults to ``An`` (zero or more results); set to ``The`` when built via
    ``the(...)``.
    """

    _domain_: DomainType | None = field(default=None, init=False)
    """
    The instances the match ranges over.

    ``None`` constructs from scratch (an underspecified, generative request); a domain
    makes it a search over those existing instances.
    """

    def __post_init__(self):
        """
        Take the matched type from :attr:`_factory_` when none was declared.

        :raises MatchTypeCannotBeDetermined: If :attr:`_factory_` names no type it
            builds.
        """
        if self._declared_type_ is not None:
            return
        self._declared_type_ = self._type_built_by_(factory=self._factory_)
        if self._declared_type_ is None:
            raise MatchTypeCannotBeDetermined(match=self)

    def __call__(self, *args: Any, **kwargs: Any) -> T | Self:
        """
        State the pattern the first time, as in ``a(Drawer)(handle=a(Handle)())``; every
        later call calls the matched instance symbolically. An unstated field is any
        value for a selective backend and generated by a generative one; an optional
        field stated as ``...`` is generated even where a generative backend would leave
        it unset.

        :param args: The positional arguments of a symbolic call.
        :param kwargs: The pattern's keyword arguments, or a symbolic call's.
        :return: This match when the pattern was set, otherwise the symbolic call.
        :raises MisplacedEllipsis: If the pattern states ``...`` for a required field or
            one holding a collection, or as a positional argument.
        :raises PositionalArgumentsInMatchPattern: If the pattern is given any other
            positional argument.
        :raises CalledMatchMultipleTimes: If the pattern of a match whose instances are
            not callable is stated twice.
        :raises CalledMatchAfterResolution: If the pattern of such a match is stated
            after the match was lowered into conditions.
        """
        if self._has_been_called or self._resolved_:
            if not self._matched_instances_are_callable_:
                raise (
                    CalledMatchAfterResolution(match=self)
                    if self._resolved_
                    else CalledMatchMultipleTimes(match=self)
                )
            return HasSymbolicOperations.__call__(self, *args, **kwargs)
        if args == (...,):
            raise MisplacedEllipsis(match=self, field_name=None)
        if args:
            raise PositionalArgumentsInMatchPattern(match=self, arguments=args)
        self._state_pattern_(
            kwargs={name: value for name, value in kwargs.items() if value is not ...}
        )
        self._fields_asked_for_ = {
            name for name, value in kwargs.items() if value is ...
        }
        optional_fields = {
            unstated_field.name
            for unstated_field in self._unstated_fields_
            if unstated_field.is_optional and not unstated_field.holds_collection
        }
        for name in self._fields_asked_for_ - optional_fields:
            raise MisplacedEllipsis(match=self, field_name=name)
        return self

    def _state_pattern_(self, *, kwargs: dict[str, Any]) -> Self:
        """
        :param kwargs: The values of the fields the pattern states; a field left to be
            generated is assigned ``...``.
        :return: This match, with the pattern stated.
        """
        self._kwargs_ = kwargs
        self._has_been_called = True
        if self._variable_ is None:
            self._create_or_update_variable_()
        return self

    @property
    def _unstated_fields_(self) -> list[UnstatedField]:
        """
        The public fields the factory of this match takes by name and its pattern does
        not state.
        """
        parameters = CallSignature.from_callable(callee=self._factory_).parameters
        return [
            UnstatedField(
                owner_type=self._type_,
                name=parameter.name,
                value_type=self._field_type_(name=parameter.name),
                holds_collection=self._field_holds_collection_(name=parameter.name),
                has_default=parameter.default is not inspect.Parameter.empty,
                dataclass_type=self._dataclass_of_field_(name=parameter.name),
                admits_none=type(None)
                in get_args(self._field_type_hint_(name=parameter.name)),
            )
            for parameter in parameters.parameters.values()
            if parameter.kind in CallSignature.kinds_passed_by_name
            and not parameter.name.startswith("_")
            and parameter.name not in self._kwargs_
        ]

    @property
    def _class_of_fields_(self) -> type | None:
        """
        The class whose fields the factory of this match takes: the factory itself if it
        is a class, else the matched type.
        """
        return self._factory_ if isclass(self._factory_) else self._type_

    def _field_type_(self, *, name: str) -> type | None:
        """
        :param name: The name of a field the factory of this match takes.
        :return: The type of its value, of its elements for a collection.
        """
        if isclass(self._factory_):
            return get_field_type_endpoint(self._class_of_fields_, name)
        return get_type_hints_of_object(self._factory_).get(name)

    def _field_holds_collection_(self, *, name: str) -> bool:
        """
        :param name: The name of a field the factory of this match takes.
        :return: Whether the field holds a collection.
        """
        wrapped_field = get_wrapped_field(self._class_of_fields_, name)
        return wrapped_field is not None and wrapped_field.holds_collection

    def _field_type_hint_(self, *, name: str) -> Any:
        """
        :param name: The name of a field the factory of this match takes.
        :return: The field's type hint; ``None`` if the factory gives none.
        """
        if dataclasses.is_dataclass(self._class_of_fields_):
            return get_type_hints_of_object(self._class_of_fields_).get(name)
        return get_type_hints_of_object(self._factory_).get(name)

    def _dataclass_of_field_(self, *, name: str) -> type | None:
        """
        :param name: The name of a field the factory of this match takes.
        :return: The dataclass the field's type hint names, alone or with ``None``;
            ``None`` for any other hint or a factory that is no dataclass.
        """
        if not dataclasses.is_dataclass(self._class_of_fields_):
            return None
        type_hint = self._field_type_hint_(name=name)
        candidates = [
            argument for argument in get_args(type_hint) if argument is not type(None)
        ]
        if len(candidates) == 1 and type(None) in get_args(type_hint):
            type_hint = candidates[0]
        return type_hint if dataclasses.is_dataclass(type_hint) else None

    def _state_fields_to_generate_(
        self,
        *,
        generation: UnstatedFieldGeneration,
        enclosing_treatment: UnstatedFieldTreatment | None = None,
        enclosing_types: tuple[type, ...] = (),
    ) -> None:
        """
        Leave every field this pattern and the patterns nested in it do not state, and
        that the generation generates, to be generated; a pattern whose fields were
        generated before is left as it is.

        :param generation: What generates the fields.
        :param enclosing_treatment: The treatment the pattern this one is nested in was
            generated under, which then holds for this one too.
        :param enclosing_types: The classes the patterns enclosing this one build.
        """
        built_types = enclosing_types + (self._type_,)
        if self._unstated_field_treatment_ is None:
            self._unstated_field_treatment_ = (
                enclosing_treatment or generation.unstated_field_treatment
            )
            self._state_generated_fields_(
                generation=generation, built_types=built_types
            )
        for nested_pattern in self._nested_patterns_:
            nested_pattern._state_fields_to_generate_(
                generation=generation,
                enclosing_treatment=self._unstated_field_treatment_,
                enclosing_types=built_types,
            )

    def _state_generated_fields_(
        self, *, generation: UnstatedFieldGeneration, built_types: tuple[type, ...]
    ) -> None:
        """
        State every field this pattern does not state and that the generation generates
        as the generation's :meth:`~UnstatedFieldGeneration.value_to_generate`, and an
        optional field without a default that is not generated as ``None``.

        :param generation: What generates the fields.
        :param built_types: The classes this pattern and the patterns enclosing it
            build.
        :raises RequiredFieldsFormACycle: If a field without a default would be
            generated as a pattern of one of those classes.
        """
        for unstated_field in self._unstated_fields_:
            is_generated = (
                unstated_field.name in self._fields_asked_for_
                or generation.generates(
                    unstated_field=unstated_field,
                    treatment=self._unstated_field_treatment_,
                )
            )
            closes_cycle = unstated_field.dataclass_type in built_types
            if is_generated and closes_cycle and not unstated_field.is_optional:
                raise RequiredFieldsFormACycle(
                    owner_type=self._type_, field_name=unstated_field.name
                )
            if is_generated and not closes_cycle:
                self._state_generated_field_(
                    name=unstated_field.name,
                    value=generation.value_to_generate(unstated_field=unstated_field),
                )
                self._generated_field_names_.add(unstated_field.name)
            elif not unstated_field.has_default:
                self._state_generated_field_(name=unstated_field.name, value=None)

    def _state_generated_field_(self, *, name: str, value: Any) -> None:
        """
        :param name: The name of a field the pattern does not state.
        :param value: What is stated for the field to be generated, or ``None``, which is then
            stated for the field, in the conditions too if they were already built.
        """
        self._kwargs_[name] = value
        if self._resolved_:
            self._resolve_stated_value_(
                field_name=name, value=value, parent=self._parent_
            )

    @property
    def _nested_patterns_(self) -> Iterator[Match]:
        """
        The patterns this pattern states as the value of a field or as an element of
        one.
        """
        for value in self._kwargs_.values():
            yield from StatedValue.from_value(value=value).nested_patterns

    @property
    def _matched_instances_are_callable_(self) -> bool:
        """
        :return: Whether instances of the matched class can be called, which is what a
            call beyond the pattern's own means.
        """
        return "__call__" in dir(self._type_)

    def _is_own_name_(self, *, name: str) -> bool:
        """
        :param name: A name that this match does not define.
        :return: Whether the name belongs to the match machinery, which keeps its own
            state behind underscore-prefixed names, leaving every other name to the
            matched class.
        """
        return name.startswith("_")

    def _quantifier_operands_(
        self, *, condition: ConditionType
    ) -> tuple[Variable[T], ConditionType]:
        """
        Overrides :meth:`Operand._quantifier_operands_`: a quantifier over a match
        ranges over the variable it describes, and states the pattern and the
        :meth:`where` conditions of each value together with *condition*.
        """
        self.resolve()
        return self._variable_, chained_logic(
            AND, *self._conditions_, *self._where_conditions_, condition
        )

    @property
    def _symbolic_expression_(self) -> Entity[T]:
        """
        :return: The query this match stands for - its pattern lowered to a selection of
            the variable it describes - which every symbolic operation on the match is
            built on, so ``a(Drawer).body`` is that query's ``body`` and carries the
            pattern.

        Operations are built *on* that query rather than read *off* it, so nothing in its
        own namespace - its modifiers, ``build``, ``evaluate`` - can stand in for a
        matched class's field of the same name.
        """
        if self._expression is not None:
            return self._expression

        if not self._resolved_:
            self.resolve()
        entity_ = MatchedEntity(_selected_variables_=(self._variable_,))
        if self._conditions_:
            entity_ = entity_.where(*self._conditions_)
        entity_._quantify_(quantifier_type=self._quantifier_type_)
        self._expression = entity_
        return entity_

    def _get_expression_(self) -> SymbolicExpression:
        return self._symbolic_expression_

    def _resolve(
        self,
        *,
        variable: Selectable | None = None,
        parent: Match | None = None,
    ) -> None:
        """
        Resolve the match by creating the variable and conditions expressions in-place.

        :param variable: An optional pre-existing variable to use for the match; if not
            provided, a new variable will be created.
        :param parent: The parent match if this is a nested match.
        """
        parent = parent or self
        self._update_fields_(variable=variable, parent=parent)
        for field_name, value in self._kwargs_.items():
            self._resolve_stated_value_(
                field_name=field_name, value=value, parent=parent
            )

    def _resolve_stated_value_(
        self, *, field_name: str, value: Any, parent: Match
    ) -> None:
        """
        Resolve what the pattern states for a field into attribute matches of this match
        and their conditions.

        :param field_name: The name of the field.
        :param value: The value the pattern states for the field.
        :param parent: The match whose variable owns the field.
        """
        resolved = StatedValue.from_value(value=value).resolve(
            match=self, field_name=field_name, parent=parent
        )
        self._children_.extend(resolved.attribute_matches)
        self._conditions_.extend(resolved.conditions)

    def _update_fields_(
        self,
        *,
        variable: Selectable | None = None,
        parent: AbstractMatchExpression | None = None,
    ):
        """
        Update the match variable, and parent.

        :param variable: The variable to use for the match. If None, a new variable will
            be created.
        :param parent: The parent match if this is a nested match.
        """
        if variable is not None:
            self._variable_ = variable
        elif self._variable_ is None:
            self._create_or_update_variable_()

        self._parent_ = parent

    def _create_or_update_variable_(self):
        """
        Create the subject variable from this match's current type and domain.

        If a subject variable already exists (``from_`` re-scoping the domain after
        ``__call__`` eagerly created one), its domain is updated in place instead of
        replacing the variable outright: conditions built earlier against ``self._variable_``
        (for example from an already-recorded ``where``) reference that same object, so
        replacing it would silently orphan them from the re-scoped domain.
        """
        if self._variable_ is None:
            from krrood.entity_query_language.factories import variable

            self._variable_ = variable(self._type_, domain=self._domain_)
            return

        self._variable_._update_domain_(
            domain=_resolve_domain(self._type_, self._domain_)
        )

    def _evaluate_natively_(self) -> Iterator:
        """
        Select the elements of the match's domain (its variable's domain, or the
        ``SymbolGraph`` for ``Symbol`` types without one) that satisfy the structural
        pattern and ``where`` conditions, in this process.

        .. note::
            Constructing *new* instances from an underspecified match is the job of a
            :class:`~krrood.entity_query_language.backends.GenerativeBackend`, not of
            the default selective evaluation.

        :return: An iterator over the matching elements.
        """
        return self._symbolic_expression_._evaluate_natively_()

    def _select_satisfying_(self, *, instances: Iterable[T]) -> Entity[T]:
        """
        Select, from instances constructed for this match, those that satisfy it.

        Construction passes the factory every value it takes, but a stated value of an
        attribute the factory does not take, such as a property, and a ``where``
        condition hold only if the constructed values happen to imply them.

        :param instances: Instances constructed from this match's pattern.
        :return: The query selecting the instances that have every value the pattern
            states for an attribute its factory does not take, and satisfy every
            ``where`` condition.
        """
        from krrood.entity_query_language.factories import entity

        self._variable_._update_domain_(domain=instances)
        selection = entity(self._variable_)
        conditions = [*self._conditions_on_stated_values_, *self._where_conditions_]
        if conditions:
            selection = selection.where(*conditions)
        return selection

    def _find_assigned_variable_(self, *, access_path_name: str) -> Variable:
        """
        :param access_path_name: The name of an attribute's access path, e.g.
            ``"Rectangle.width"``, which is also the name of the model variable the
            attribute corresponds to.
        :return: The variable this match's pattern assigns to that attribute.
        :raises NoAttributeWithAccessPathName: If the pattern assigns a variable to no
            attribute with that access path name.
        """
        for attribute_match in self._matches_with_variables_:
            if attribute_match.name_from_variable_access_path == access_path_name:
                return attribute_match.assigned_variable
        raise NoAttributeWithAccessPathName(
            match=self, access_path_name=access_path_name
        )

    def _construct_instance_from_bindings_(self, *, bindings: Bindings) -> T:
        """
        Construct an instance of the matched type from the values the bindings give the
        variables of this match's pattern, leaving the pattern itself unchanged.

        An attribute whose assigned variable the bindings do not bind takes the value
        the pattern states for it.

        :param bindings: The values of the pattern's variables, keyed by the identifier
            of the variable assigned to each attribute.
        :return: The constructed instance.
        :raises UnboundPatternVariable: If the bindings do not bind a variable that
            states no value of its own.
        """
        self.resolve()
        return self._factory_(
            **{
                keyword: self._construct_argument_from_bindings_(
                    keyword=keyword, bindings=bindings
                )
                for keyword in self._factory_keyword_arguments_
            }
        )

    def _construct_argument_from_bindings_(
        self, *, keyword: str, bindings: Bindings
    ) -> Any:
        """
        :param keyword: A keyword argument of the pattern that is passed to the factory.
        :param bindings: The values of the pattern's variables, keyed by the identifier
            of the variable assigned to each attribute.
        :return: The value the keyword's attribute takes under the bindings; a list-like
            value whose elements are matched one by one is rebuilt from its elements.
        """
        attribute_matches = [
            attribute_match
            for attribute_match in self._children_
            if attribute_match.attribute_name == keyword
        ]
        return StatedValue.from_value(value=self._kwargs_[keyword]).construct_value(
            attribute_matches=attribute_matches, bindings=bindings
        )

    @property
    def _conditions_on_stated_values_(self) -> Iterator[ConditionType]:
        """
        :return: The conditions requiring an attribute to have the plain value the
            pattern states for it, anywhere in the pattern, where the factory building
            the attribute's owner does not take it. A value the factory takes is its
            to keep under any name, and an attribute left to be generated or given a
            symbolic value states no single value.
        """
        for attribute_match in self._matches_with_variables_:
            value = attribute_match.assigned_value
            if isinstance(value, MatchAssignedValue) or value is ...:
                continue
            if attribute_match._stating_match_._is_factory_parameter_(
                keyword=attribute_match.attribute_name
            ):
                continue
            yield from attribute_match._conditions_

    @property
    def _has_cause_attributes_(self) -> bool:
        """
        :return: Whether any attribute anywhere in this match's pattern (including nested
            matches) is marked with :func:`~krrood.entity_query_language.factories.cause` --
            a ``do()``-intervention target only a causal backend can resolve.
        """
        return any(
            isinstance(attribute_match.assigned_value, Cause)
            for attribute_match in self._matches_with_variables_
        )

    def _is_kept_out_of_construction_(self, *, keyword: str, value_type: type) -> bool:
        """
        A keyword the factory does not take still belongs to the pattern when it names
        an attribute of the matched class, such as a property or a method, since the
        constructed instance provides it.

        A keyword marked with a causal role names an aggregation statistic of the
        matched class, which grounding computes.
        """
        return self._is_pattern_keyword_kept_out_of_construction_(
            factory=self._factory_,
            matched_type=self._type_,
            keyword=keyword,
            value_type=value_type,
        )

    @staticmethod
    @lru_cache(maxsize=None)
    def _is_pattern_keyword_kept_out_of_construction_(
        *,
        factory: Callable[..., Any],
        matched_type: type,
        keyword: str,
        value_type: type,
    ) -> bool:
        """
        :param factory: The factory constructing the matched instance.
        :param matched_type: The matched class.
        :param keyword: A keyword of the pattern.
        :param value_type: The type of the value the pattern gives for that keyword.
        :return: Whether that keyword is left out of construction, decided once per
            factory, matched class, keyword and value type.
        """
        if CallSignature.from_callable(callee=factory).accepts_keyword(keyword=keyword):
            return False
        return keyword in dir(matched_type) or issubclass(value_type, CausalRoleMarker)

    @property
    def _name_(self) -> str:
        type_name = self._type_.__name__ if self._type_ is not None else "?"
        return f"Match({type_name})"

    def __repr__(self):
        return self._name_

    def __str__(self):
        return self._name_

    def where(self, *conditions: ConditionType) -> Self:
        """
        Constrain the matched instance by conditions, on top of the pattern.

        The conditions are also kept on the match itself, since a generative backend
        reads them from the pattern rather than from the lowered query.

        :param conditions: The conditions the matched instance must satisfy.
        :return: This match.
        """
        self._where_conditions_.extend(conditions)
        self._symbolic_expression_.where(*conditions)
        return self

    def having(self, *conditions: ConditionType) -> Self:
        """
        Constrain the grouped results of the lowered query.

        :param conditions: The conditions a group must satisfy.
        :return: This match.
        """
        self._symbolic_expression_.having(*conditions)
        return self

    def ordered_by(
        self,
        *,
        variable: Selectable[T] | Any,
        descending: bool = False,
        key: Callable | None = None,
    ) -> Self:
        """
        Order the matched instances by the given expression.

        :param variable: The expression to order by.
        :param descending: Whether to order the results in descending order.
        :param key: A function to extract the key from the expression's value.
        :return: This match.
        """
        self._symbolic_expression_.ordered_by(
            variable=variable, descending=descending, key=key
        )
        return self

    def distinct(self, *on: Selectable | Any) -> Self:
        """
        Keep only matched instances that differ in the given expressions.

        :param on: The expressions the results must differ in; the matched instance by
            default.
        :return: This match.
        """
        self._symbolic_expression_.distinct(*on)
        return self

    def grouped_by(self, *variables_to_group_by: Selectable | Any) -> Self:
        """
        Group the matched instances by the given expressions.

        :param variables_to_group_by: The expressions to group the results by.
        :return: This match.
        """
        self._symbolic_expression_.grouped_by(*variables_to_group_by)
        return self

    def limit(self, *, n: int) -> Self:
        """
        Return at most ``n`` matched instances.

        :param n: The maximum number of results to return.
        :return: This match.
        """
        self._symbolic_expression_.limit(n=n)
        return self

    @property
    def _limit_(self) -> int | None:
        """
        :return: The most matched instances this match returns, or ``None`` if it was
            given no :meth:`limit`.
        """
        return self._get_expression_()._limit_

    def causes_effect(self, *conditions: ConditionType) -> Match[T]:
        """
        Mark condition(s) as the effect side of a causal query, e.g.
        ``a(Pick)(arm=cause).causes_effect(pick.action.status == SUCCESS)``.

        Sugar for ``self.where(CausesEffect(and_(*conditions), cause_attributes=...))``:
        semantically identical to an ordinary ``.where()`` under every backend except
        :class:`~krrood.parametrization.probabilistic_backend.ProbabilisticBackend`, which reads
        the wrapped condition to find which variable(s) a
        :data:`~krrood.entity_query_language.factories.cause` search should optimize for.
        The ``cause``-marked attribute(s) are also attached to the built
        :class:`~krrood.entity_query_language.operators.causal.CausesEffect` node, so its
        verbalization can name them.

        :param conditions: One literal comparator, or several combined with AND.
        :return: This match, for chaining.
        """
        # `and_` stays a local import: factories.py imports this module, so a module-level
        # import here would be circular.
        from krrood.entity_query_language.factories import and_

        cause_attributes = [
            attribute_match.attribute
            for attribute_match in self._matches_with_variables_
            if isinstance(attribute_match.assigned_value, Cause)
        ]
        return self.where(
            CausesEffect(_child_=and_(*conditions), cause_attributes=cause_attributes)
        )

    def from_(self, *, domain: DomainType) -> Self:
        """
        Range the match over ``domain`` instead of over all instances of its type.

        A domain does not commit the match to selection: the chosen backend decides what to do
        with it (a selective backend finds the matching existing instances, a generative backend
        constructs or completes them), so this stays a :class:`Match`. Use :attr:`expression` to
        get the lowered selection query when you need symbolic attribute access (``.parent`` /
        ``.child``) on a name the match's own methods shadow, ``the(...)`` or ``set_of(...)``.

        .. note::
            ``__call__`` eagerly creates a subject variable before the domain is known (and with
            no domain that is a SymbolGraph-wide variable for Symbol types). ``_create_or_update_variable_``
            re-scopes that same variable's domain in place (see its docstring) rather than
            replacing it, so a ``where`` recorded before this call keeps referencing the correct,
            now domain-scoped, variable.

        An expression as ``domain`` ranges the match, for each binding of the expression,
        over the instances of its type among the elements of the value it evaluates to.

        :param domain: The instances the match ranges over.
        :return: This match, for chaining.
        """
        self._domain_ = domain
        self._create_or_update_variable_()
        return self


@dataclass(kw_only=True, eq=False)
class AttributeMatch(AbstractMatchExpression[T]):
    """
    A class representing an attribute assignment in a Match statement.
    """

    _parent_: AbstractMatchExpression = field(kw_only=True)
    """
    The parent match expression.
    """

    attribute_name: str = field(kw_only=True)
    """
    The name of the attribute to assign the value to.
    """

    index_access: Any | None = None
    """
    The index  that is accessed.

    Is not None if the attribute is an indexable object.
    """

    ranges_over_elements: bool = False
    """
    Whether this match stands for an element of the collection the attribute holds,
    rather than for the attribute itself.
    """

    assigned_value: Literal | Match | None = None
    """
    The value to assign to the attribute, which can be a Match instance or a Literal.
    """

    _variable_: Attribute = field(default=None, kw_only=True)
    """
    The symbolic variable representing the attribute.
    """

    def __post_init__(self):
        if isinstance(self.assigned_value, Match):
            self._children_ = self.assigned_value._children_

    @cached_property
    def _symbolic_expression_(self) -> CanBehaveLikeAVariable[T] | T:
        """
        :return: The symbolic attribute this match stands for, which is the variable it
            assigns the matched value to.
        """
        if not self._variable_:
            self.resolve()
        return self._variable_

    def _resolve(self):
        """
        Resolve the attribute assignment by creating the conditions and applying the
        necessary mappings to the attribute.

        A pattern evaluated before it was nested still restricts the attribute.
        """
        if self.assigned_value is ...:
            return

        if not isinstance(self.assigned_value, AbstractMatchExpression):
            self._conditions_.append(self.attribute == self.assigned_variable)
            return

        if self.assigned_value._resolved_:
            self._conditions_.append(self.attribute == self.assigned_variable)
            self._conditions_.extend(self.assigned_value._conditions_)
            return

        self.assigned_value.resolve(variable=self.attribute, parent=self)

        if self.is_type_filter_needed:
            self._conditions_.append(
                HasType(variable=self.attribute, types_=self.assigned_value._type_)
            )

        self._conditions_.extend(self.assigned_value._conditions_)

    @cached_property
    def assigned_variable(self) -> SymbolicExpression:
        """
        :return: The symbolic variable representing the assigned value; a plain value
            stands for nothing symbolic and is wrapped in a literal of the attribute's
            type.
        """
        if not isinstance(self.assigned_value, MatchAssignedValue):
            return Literal(
                _name__=self.attribute._name_,
                _type_=self._type_,
                _value_=self.assigned_value,
            )
        return self.assigned_value._as_assigned_variable_(attribute_type=self._type_)

    @cached_property
    def attribute(self) -> Attribute:
        """
        :return: the attribute of the variable.
        :raises NoneWrappedFieldError: If the attribute does not have a WrappedField.
        """
        if self._variable_ is not None:
            return self._variable_

        attr: Attribute = getattr(self._parent_._variable_, self.attribute_name)
        if self.index_access is not None:
            attr = attr[self.index_access]
        if self.ranges_over_elements:
            attr = Variable(_domain_=attr)
        self._variable_ = attr
        return attr

    @property
    def is_assigned_to_ellipsis(self) -> bool:
        """
        Whether the attribute is assigned ``...`` itself; a collection holding ``...``
        as an element does not count.
        """
        return self.assigned_value is ...

    @cached_property
    def is_type_filter_needed(self):
        """
        :return: True if a type filter condition is needed for the attribute assignment, else False.
        """
        attr_type = self._type_
        return (not attr_type) or (
            (self.assigned_value._type_ and self.assigned_value._type_ is not attr_type)
            and issubclass(self.assigned_value._type_, attr_type)
        )

    @property
    def _name_(self) -> str:
        return f"{self._parent_._name_}.{self.attribute_name}"

    def __repr__(self):
        return self._name_

    def __str__(self):
        return self._name_

    def construct_value_from_bindings(self, *, bindings: Bindings) -> Any:
        """
        :param bindings: The values of the pattern's variables, keyed by the identifier
            of the variable assigned to each attribute.
        :return: The value this attribute takes under the bindings: the
            :attr:`_value_of_ungenerated_field` of a generated field that they do not bind, in no
            field of its pattern either; else an instance constructed from them for a
            nested match, otherwise the value of the assigned variable evaluated under
            them.
        :raises UnboundPatternVariable: If the bindings do not bind the assigned
            variable and it states no value of its own.
        """
        if isinstance(self.assigned_value, Match):
            if self._is_generated_field_the_bindings_leave_unbound(
                bound=any(
                    match.assigned_variable._id_ in bindings
                    for match in self.assigned_value._matches_with_variables_
                )
            ):
                return self._value_of_ungenerated_field
            return self.assigned_value._construct_instance_from_bindings_(
                bindings=bindings
            )
        if self._is_generated_field_the_bindings_leave_unbound(
            bound=self.assigned_variable._id_ in bindings
        ):
            return self._value_of_ungenerated_field
        if (
            not isinstance(self.assigned_variable, Literal)
            and self.assigned_variable._id_ not in bindings
        ):
            raise UnboundPatternVariable(attribute_match=self)
        return next(
            self.assigned_variable._evaluate_(
                sources=OperationResult(bindings=bindings)
            )
        ).value

    def _is_generated_field_the_bindings_leave_unbound(self, *, bound: bool) -> bool:
        """
        :param bound: Whether the bindings give the field, or any field of the pattern
            assigned to it, a value.
        :return: Whether the field was generated, the bindings give it no value, and it has
            a value of its own to keep: :attr:`_value_of_ungenerated_field`.
        """
        return (
            self.attribute_name in self._stating_match_._generated_field_names_
            and not bound
            and self._ungenerated_field_has_a_value
        )

    @property
    def _default_of_field(self) -> Any:
        """
        The default of the field this attribute is, as the factory of the stating match
        takes it; :data:`inspect.Parameter.empty` if it has none.
        """
        parameter = CallSignature.from_callable(
            callee=self._stating_match_._factory_
        ).parameters.parameters.get(self.attribute_name)
        return inspect.Parameter.empty if parameter is None else parameter.default

    @property
    def _field_admits_none(self) -> bool:
        """
        Whether the type hint of the field this attribute is admits ``None``.
        """
        return type(None) in get_args(
            self._stating_match_._field_type_hint_(name=self.attribute_name)
        )

    @property
    def _ungenerated_field_has_a_value(self) -> bool:
        """
        Whether the field this attribute is has a value to take when it is left to be
        generated and not generated: a default, or ``None`` if its type admits it.
        """
        return self._default_of_field is not inspect.Parameter.empty or (
            self._field_admits_none
        )

    @property
    def _value_of_ungenerated_field(self) -> Any:
        """
        The value the field this attribute is takes when it is left to be generated and
        not generated: its default, or ``None`` without one.
        """
        default = self._default_of_field
        return None if default is inspect.Parameter.empty else default

    @property
    def _stating_match_(self) -> Match:
        """
        :return: The match whose pattern states this attribute, and whose factory
            builds the object owning it.
        """
        if isinstance(self._parent_, AttributeMatch):
            return self._parent_.assigned_value
        return self._parent_

    @property
    def name_from_variable_access_path(self):
        """
        :return: The last name from the variables access path. This is similar to `self._name_` but without `Match`
        specific wrappings.
        """
        return self._variable_._access_path_[-1]._name_

    @property
    def _type_(self) -> type[T] | None:
        """
        Like :attr:`Match._type_`, but without a declared type or variable, the type of
        the field this attribute is, as the class of the enclosing pattern's fields
        declares it.
        """
        result = super()._type_
        if result is not None:
            return result

        if not isinstance(self._parent_, AttributeMatch):
            return None

        if isclass(self._parent_.assigned_value._factory_):
            return get_field_type_endpoint(
                self._parent_.assigned_value._class_of_fields_,
                self._variable_._attribute_name_,
            )
        else:
            return get_type_hints_of_object(self._parent_.assigned_value._factory_)[
                self._variable_._attribute_name_
            ]


def construct_graph_and_get_root(
    node_data: AbstractMatchExpression, graph: rx.PyDAG | None = None
) -> RWXNode:
    """
    Construct a graph representation of the match expression and return the root node.

    :param node_data: The root node of the match expression.
    :param graph: The graph to construct the subgraph in.
    :return: The root node of the constructed subgraph.
    """
    graph = graph or rx.PyDAG()
    node = RWXNode(name=node_data._name_, graph=graph, data=node_data)
    for child in node_data._children_:
        child_node = construct_graph_and_get_root(child, graph=graph)
        child_node.parent = node
    return node


# %% values a pattern states for a field


@dataclass(kw_only=True)
class ResolvedStatedValue:
    """
    The attribute matches and conditions a value a pattern states for a field resolves
    into.
    """

    attribute_matches: list[AttributeMatch]
    """
    The resolved attribute match of the field, or of every element stated for it.
    """

    conditions: list[ConditionType]
    """
    The conditions that the field has the stated value.
    """


@dataclass(kw_only=True)
class StatedValue(ABC):
    """
    What a pattern states for a field: a single value, or the elements of a collection,
    which are matched one by one.
    """

    @classmethod
    def from_value(cls, *, value: Any) -> StatedValue:
        """
        :param value: The value a pattern states for a field.
        :return: For a collection of
            :attr:`~krrood.class_diagrams.collection_kind.CollectionKind.ELEMENT_SEQUENCE`
            with a pattern, a variable or ``...`` among its elements, a
            :class:`CollectionPattern` if it is a set and a :class:`SequencePattern`
            otherwise; a :class:`SingleStatedValue` for any other value.
        """
        if not isinstance(value, CollectionKind.ELEMENT_SEQUENCE.value) or not any(
            ElementwisePattern.is_matched_alone(element=element) for element in value
        ):
            return SingleStatedValue(value=value)
        if isinstance(value, collections.abc.Set):
            return CollectionPattern(elements=value)
        return SequencePattern(elements=value)

    @property
    @abstractmethod
    def nested_patterns(self) -> list[Match]:
        """
        The patterns stated as the value or as an element of it.
        """

    @abstractmethod
    def resolve(
        self, *, match: Match, field_name: str, parent: Match
    ) -> ResolvedStatedValue:
        """
        :param match: The match whose pattern states the value.
        :param field_name: The name of the field the value is stated for.
        :param parent: The match whose variable owns the field.
        :return: The attribute matches and conditions the value resolves into.
        """

    @abstractmethod
    def construct_value(
        self, *, attribute_matches: list[AttributeMatch], bindings: Bindings
    ) -> Any:
        """
        :param attribute_matches: The attribute matches :meth:`resolve` gave.
        :param bindings: The values of the pattern's variables, keyed by the identifier
            of the variable assigned to each attribute.
        :return: The value the field takes under the bindings.
        """


@dataclass(kw_only=True)
class SingleStatedValue(StatedValue):
    """
    A value a pattern states for a field as a whole, such as a literal, a variable or a
    nested pattern.
    """

    value: Any
    """
    The value the pattern states.
    """

    @property
    def nested_patterns(self) -> list[Match]:
        return [self.value] if isinstance(self.value, Match) else []

    def resolve(
        self, *, match: Match, field_name: str, parent: Match
    ) -> ResolvedStatedValue:
        attribute_match = AttributeMatch(
            _parent_=parent, attribute_name=field_name, assigned_value=self.value
        )
        attribute_match.resolve()
        return ResolvedStatedValue(
            attribute_matches=[attribute_match],
            conditions=list(attribute_match._conditions_),
        )

    def construct_value(
        self, *, attribute_matches: list[AttributeMatch], bindings: Bindings
    ) -> Any:
        return attribute_matches[0].construct_value_from_bindings(bindings=bindings)


@dataclass(kw_only=True)
class ElementwisePattern(StatedValue, ABC):
    """
    The elements a pattern states for a collection, each matched on its own, where a
    ``...`` stands for elements the pattern does not state.
    """

    elements: Collection[Any]
    """
    The collection the pattern states, of
    :attr:`~krrood.class_diagrams.collection_kind.CollectionKind.ELEMENT_SEQUENCE`.
    """

    @staticmethod
    def is_matched_alone(*, element: Any) -> bool:
        """
        :param element: An element a pattern states for a collection.
        :return: Whether it is a pattern, a variable or ``...``, which make a collection
            be matched element by element rather than as one value.
        """
        return element is ... or isinstance(
            element, (AbstractMatchExpression, Variable)
        )

    @property
    def leaves_elements_open(self) -> bool:
        """
        Whether the pattern contains a ``...``.
        """
        return any(element is ... for element in self.elements)

    @property
    def nested_patterns(self) -> list[Match]:
        return [element for element in self.elements if isinstance(element, Match)]

    def construct_value(
        self, *, attribute_matches: list[AttributeMatch], bindings: Bindings
    ) -> Any:
        """
        The collection is rebuilt, of the type the pattern states, from the value of
        every attribute match.
        """
        return type(self.elements)(
            attribute_match.construct_value_from_bindings(bindings=bindings)
            for attribute_match in attribute_matches
        )


@dataclass(kw_only=True)
class SequencePattern(ElementwisePattern):
    """
    The elements a pattern states for a list or tuple, in which every ``...`` stands for
    any number of elements, none included, at its place.
    """

    elements: list | tuple
    """
    The list or tuple the pattern states.
    """

    @cached_property
    def stated_elements_by_position(self) -> dict[int, Any]:
        """
        Every element other than ``...``, keyed by its position in a list the pattern
        matches: counted from the start before the first ``...``, and from the end, as a
        negative index, after the last one.

        :raises StatedElementsBetweenEllipsesInPattern: If an element lies between two
            ``...``.
        """
        ellipses = [
            index for index, element in enumerate(self.elements) if element is ...
        ]
        if not ellipses:
            return dict(enumerate(self.elements))
        if any(
            element is not ... for element in self.elements[ellipses[0] : ellipses[-1]]
        ):
            raise StatedElementsBetweenEllipsesInPattern(elements=self.elements)
        after_the_last_ellipsis = self.elements[ellipses[-1] + 1 :]
        return {
            **dict(enumerate(self.elements[: ellipses[0]])),
            **{
                index - len(after_the_last_ellipsis): element
                for index, element in enumerate(after_the_last_ellipsis)
            },
        }

    def resolve(
        self, *, match: Match, field_name: str, parent: Match
    ) -> ResolvedStatedValue:
        """
        Every stated element is matched by the element at its position; a ``...`` states
        no element.

        :raises SequencePatternForUnorderedCollection: If the field holds a collection
            without order.
        """
        collection_class = get_origin(match._field_type_hint_(name=field_name))
        if isclass(collection_class) and issubclass(
            collection_class, collections.abc.Set
        ):
            raise SequencePatternForUnorderedCollection(
                match=match, field_name=field_name
            )
        attribute_matches = [
            AttributeMatch(
                _parent_=parent,
                attribute_name=field_name,
                index_access=position,
                assigned_value=element,
            )
            for position, element in self.stated_elements_by_position.items()
        ]
        for attribute_match in attribute_matches:
            attribute_match.resolve()
        conditions = [
            condition
            for attribute_match in attribute_matches
            for condition in attribute_match._conditions_
        ]
        if self.leaves_elements_open:
            conditions.append(
                Length(iterable=getattr(parent._variable_, field_name))
                >= len(self.stated_elements_by_position)
            )
        return ResolvedStatedValue(
            attribute_matches=attribute_matches, conditions=conditions
        )


@dataclass(kw_only=True)
class CollectionPattern(ElementwisePattern):
    """
    The elements a pattern states for a collection without order, each matched by a
    distinct element of it, where a ``...`` allows further elements besides them.
    """

    elements: set | frozenset | SortedSet
    """
    The set the pattern states.
    """

    def resolve(
        self, *, match: Match, field_name: str, parent: Match
    ) -> ResolvedStatedValue:
        """
        Every stated element is matched by an element of its own; the collection holds
        as many elements as stated, or at least as many with ``...``.
        """
        element_matches = [
            AttributeMatch(
                _parent_=parent,
                attribute_name=field_name,
                assigned_value=element,
                ranges_over_elements=True,
            )
            for element in self.elements
            if element is not ...
        ]
        for element_match in element_matches:
            element_match.resolve()
        return ResolvedStatedValue(
            attribute_matches=element_matches,
            conditions=self._conditions(
                collection=getattr(parent._variable_, field_name),
                element_matches=element_matches,
            ),
        )

    def _conditions(
        self,
        *,
        collection: CanBehaveLikeAVariable,
        element_matches: list[AttributeMatch],
    ) -> list[ConditionType]:
        """
        :param collection: The collection the pattern constrains.
        :param element_matches: The resolved match of every stated element, each
            standing for an element of the collection.
        :return: The conditions that the collection holds as many elements as stated,
            or at least as many with ``...``, and some distinct elements of it match the
            stated ones; a stated element that states nothing needs only its place.
        """
        number_stated = len(element_matches)
        length = Length(iterable=collection)
        length_condition = (
            length >= number_stated
            if self.leaves_elements_open
            else length == number_stated
        )
        element_conditions = [
            condition
            for element_match in element_matches
            for condition in element_match._conditions_
        ]
        if not element_conditions:
            return [length_condition]
        elements = [element_match.attribute for element_match in element_matches]
        matched = chained_logic(
            AND,
            *element_conditions,
            *(
                first != second
                for index, first in enumerate(elements)
                for second in elements[index + 1 :]
            ),
        )
        for element in reversed(elements):
            matched = Exists(left=element, right=matched)
        return [length_condition, matched]
