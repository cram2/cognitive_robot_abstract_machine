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

from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from inspect import isclass
from typing_extensions import (
    Callable,
    TYPE_CHECKING,
    Self,
    Iterator,
    Iterable,
    Any,
    Mapping,
)

import rustworkx as rx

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
    IndexByValue,
)
from krrood.entity_query_language.core.variable import (
    DomainType,
    ListedValues,
    Literal,
    Variable,
)
from krrood.entity_query_language.evaluable import Evaluable
from krrood.entity_query_language.exceptions import (
    CalledMatchAfterResolution,
    CalledMatchMultipleTimes,
    MatchTypeCannotBeDetermined,
    PatternWithConditionsCopied,
    MisplacedEllipsis,
    PositionalArgumentsInMatchPattern,
    RequiredFieldsFormACycle,
    NoAttributeWithAccessPathName,
    UnboundPatternVariable,
)
from krrood.entity_query_language.operators.core_logical_operators import (
    AND,
    chained_logic,
)
from krrood.entity_query_language.predicate import HasType
from krrood.entity_query_language.query.quantifiers import An, ResultQuantifier
from krrood.entity_query_language.query.query import MatchedEntity
from krrood.entity_query_language.query.query_modifiers import HasQueryModifiers
from krrood.entity_query_language.utils import T
from krrood.patterns.factory_and_kwargs import HasFactoryAndKwargs
from krrood.rustworkx_utils.rxnode import RWXNode
from krrood.entity_query_language.class_diagram_lookup import (
    get_field_type_endpoint,
)
from krrood.entity_query_language.query.implied_domain import (
    ImpliedFieldDomain,
    ImpliedFieldDomainOfPatterns,
)
from krrood.entity_query_language.query.operations import Where
from krrood.entity_query_language.query.match_expression import (
    AbstractMatchExpression,
)
from krrood.entity_query_language.query.stated_values import (
    EnumeratedSetPattern,
    StatedValue,
)
from krrood.class_diagrams.collection_kind import CollectionKind
from krrood.class_diagrams.values_by_field import ValuesByField
from krrood.class_diagrams.utils import get_type_hints_of_object
from krrood.class_diagrams.factory_parameter import (
    FactoryParameter,
)
from krrood.entity_query_language.query.unstated_fields import UnstatedFieldTreatment

if TYPE_CHECKING:
    from krrood.entity_query_language.factories import ConditionType
    from krrood.entity_query_language.query.unstated_field_generation import (
        UnstatedFieldGeneration,
    )
    from krrood.entity_query_language.query.query import Entity, Query

# %% the value a built object stands for


def keep_unchanged(value: T) -> T:
    """
    :param value: The object a pattern's factory built.
    :return: The object itself, for a pattern whose built object is the value it stands
        for.
    """
    return value


# %% patterns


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

    _copied_match_: Match | None = field(default=None, init=False, repr=False)
    """
    The match whose pattern this one is a copy of, whose variables conditions of that
    match refer to; ``None`` for a match that is no copy.
    """

    _copied_domains_: list[ImpliedFieldDomain] = field(
        default_factory=list, init=False, repr=False
    )
    """
    The domains the conditions of the :attr:`_copied_match_` imply, which also hold for
    the patterns this copy states.
    """

    _enumerated_set_types_: ValuesByField[type] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The type of the collection of every field without order, such as a set, whose
    elements this pattern states as a list, each at a position of its own.
    """

    _value_conversion_: Callable[[Any], T] = field(default=keep_unchanged, kw_only=True)
    """
    What turns the object the factory builds into the value the pattern stands for, such
    as a stored form of an object into the object; :func:`keep_unchanged` when the built
    object is that value.
    """

    def __post_init__(self):
        """
        Take the matched type from :attr:`_factory_` when none was declared, and create
        the variable the match describes, so a match reads the same whether its pattern
        is stated or not.

        :raises MatchTypeCannotBeDetermined: If :attr:`_factory_` names no type it
            builds.
        """
        if self._declared_type_ is None:
            self._declared_type_ = self._type_built_by_(factory=self._factory_)
        if self._declared_type_ is None:
            raise MatchTypeCannotBeDetermined(match=self)
        self._create_or_update_variable_()

    def __call__(self, *args: Any, **kwargs: Any) -> T | Self:
        """
        State the pattern the first time, as in ``a(Drawer)(handle=a(Handle))``; every
        later call calls the matched instance symbolically. An unstated field is any
        value for a selective backend and generated by a generative one, a field stated
        as ``...`` even where the generative backend would leave it unset.

        :param args: The positional arguments of a symbolic call.
        :param kwargs: The pattern's keyword arguments, or a symbolic call's.
        :return: This match when the pattern was set, otherwise the symbolic call.
        :raises MisplacedEllipsis: If the pattern states ``...`` for a field the factory
            does not take or one holding a collection, or as a positional argument.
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
            kwargs={
                name: value
                for name, value in kwargs.items()
                if not StatedValue.is_left_open(value=value)
            }
        )
        self._fields_asked_for_ = {
            name
            for name, value in kwargs.items()
            if StatedValue.is_left_open(value=value)
        }
        misplaced_ellipsis = next(
            (
                name
                for name in self._fields_asked_for_
                if name not in self._factory_parameters_
                or not self._factory_parameters_[name].is_public
                or self._factory_parameters_[name].holds_collection
            ),
            None,
        )
        if misplaced_ellipsis is not None:
            raise MisplacedEllipsis(match=self, field_name=misplaced_ellipsis)
        return self

    def _pattern_copy_(
        self,
        *,
        replaced_values: dict[str, Any],
        satisfied_conditions: Iterable[ConditionType] = (),
        enumerated_set_types: Mapping[str, type] | None = None,
    ) -> Match[T]:
        """
        :param replaced_values: Values that replace those the pattern states, keyed by
            the field name.
        :param satisfied_conditions: Conjuncts of the conditions of this match that the
            copy does without, since its pattern satisfies them.
        :param enumerated_set_types: The :attr:`_enumerated_set_types_` among the
            replaced values; none if not given.
        :return: An unresolved match of the same class, pattern and treatment of
            unstated fields, with the replaced values and the domains the conditions of
            this match imply, every pattern nested in it copied the same way.
        :raises PatternWithConditionsCopied: If the match or a pattern nested in it has
            any other condition that refers to its variables.
        """
        satisfied_ids = {condition._id_ for condition in satisfied_conditions}
        conditions = [
            condition
            for condition in self._conditions_beyond_implied_domains_
            if condition._id_ not in satisfied_ids
        ]
        if any(not isinstance(condition, Literal) for condition in conditions):
            raise PatternWithConditionsCopied(match=self)
        copied_values = {
            name: self._copied_value_(value=value)
            for name, value in self._kwargs_.items()
            if name not in replaced_values
        }
        copy = Match(
            _factory_=self._factory_,
            _declared_type_=self._declared_type_,
            _value_conversion_=self._value_conversion_,
        )
        copy._domain_ = self._domain_
        copy._copied_match_ = self
        copy._unstated_field_treatment_ = self._unstated_field_treatment_
        copy._generated_field_names_ = set(self._generated_field_names_)
        copy._fields_asked_for_ = set(self._fields_asked_for_)
        copy._enumerated_set_types_ = {
            **{
                name: collection_type
                for name, collection_type in self._enumerated_set_types_.items()
                if name not in replaced_values
            },
            **(enumerated_set_types or {}),
        }
        copy._where_conditions_ = conditions
        copy._state_pattern_(kwargs={**copied_values, **replaced_values})
        copy._copied_domains_ = [
            *self._copied_domains_,
            *ImpliedFieldDomain.from_conditions(conditions=self._where_conditions_),
        ]
        for domain in copy._copied_domains_:
            copy._state_implied_domain_(domain=domain)
        return copy

    @property
    def _states_a_literal_(self) -> bool:
        """
        Whether this pattern, or a pattern nested in it, states a literal value for a
        field, other than ``None`` and the values generated for unstated fields.
        """
        return any(
            StatedValue.fixes_a_literal(value=value)
            for name, stated in self._kwargs_.items()
            if name not in self._generated_field_names_
            for value in StatedValue.values_within(value=stated)
        )

    @property
    def _ranges_over_values_(self) -> bool:
        """
        Whether this pattern, or a pattern nested in it, leaves a field to be chosen among
        given values: those of a variable, or of the domain a condition implies.
        """
        return (
            bool(self._copied_domains_)
            or any(
                ImpliedFieldDomain.from_condition(condition=conjunct) is not None
                for conjunct in Where.split_conjunctions(
                    conditions=self._where_conditions_
                )
            )
            or any(
                isinstance(value, MatchAssignedValue) and value._is_chosen_among_values_
                for stated in self._kwargs_.values()
                for value in StatedValue.values_within(value=stated)
            )
        )

    @property
    def _is_chosen_among_values_(self) -> bool:
        """
        Whether the instance is one of a given domain, or a field of it is left to be
        chosen among given values.
        """
        return self._domain_ is not None or self._ranges_over_values_

    @property
    def _leaves_every_value_open_(self) -> bool:
        """
        Whether this pattern states nothing but what was generated for its fields, and
        no condition, so that it stands for any instance of its class.
        """
        return not self._where_conditions_ and all(
            name in self._generated_field_names_
            and (
                value is None
                or StatedValue.is_left_open(value=value)
                or (isinstance(value, Match) and value._leaves_every_value_open_)
            )
            for name, value in self._kwargs_.items()
        )

    @property
    def _conditions_beyond_implied_domains_(self) -> list[ConditionType]:
        """
        The conjuncts of the :meth:`where` conditions that imply no domain of a field.
        """
        return [
            conjunct
            for conjunct in Where.split_conjunctions(conditions=self._where_conditions_)
            if ImpliedFieldDomain.from_condition(condition=conjunct) is None
        ]

    @property
    def _has_conditions_to_take_(self) -> bool:
        """
        Whether this pattern, or a pattern nested in it, has a condition that implies no
        domain of a field, without which it cannot be copied.
        """
        return bool(self._conditions_beyond_implied_domains_) or any(
            nested._has_conditions_to_take_ for nested in self._nested_patterns_
        )

    def _state_implied_domain_(self, *, domain: ImpliedFieldDomain) -> None:
        """
        State the domain for its field in every pattern of this copy that the domain
        describes and that leaves the field open; a stated value outside the domain
        leaves this copy without a solution.

        :param domain: One of the :attr:`_copied_domains_`.
        :raises PatternWithConditionsCopied: If a described pattern states a value for
            the field of which only some are in the domain.
        """
        described_patterns = ImpliedFieldDomainOfPatterns.from_pattern(
            pattern=self, domain=domain
        )
        for described in described_patterns.described_patterns:
            described._restrict_open_field_(domain=domain)
        if described_patterns.is_violated_by_stated_values():
            self._where_conditions_.append(Literal(_value_=False))
        elif not described_patterns.is_satisfied_by_stated_values():
            raise PatternWithConditionsCopied(match=self._copied_match_)

    def _restrict_open_field_(self, *, domain: ImpliedFieldDomain) -> None:
        """
        Restrict the field of the domain to its values if this pattern does not state
        the field itself, within the domain stated for the field before, if any; a field
        its factory does not take stays unrestricted.

        :param domain: A domain of a field of this pattern.
        """
        name = domain.field_name
        is_stated = name in self._kwargs_ and name not in self._generated_field_names_
        if (
            is_stated
            or name not in self._factory_parameters_
            or self._factory_parameters_[name].holds_collection
        ):
            return
        current = self._kwargs_.get(name)
        values = list(domain.values)
        if isinstance(current, Variable) and isinstance(
            current._values_domain_, ListedValues
        ):
            values = [value for value in values if value in current._values_domain_]
        self._state_generated_field_(
            name=name,
            value=Variable(
                _type_=self._factory_parameters_[name].type_endpoint, _domain_=values
            ),
        )
        self._generated_field_names_.add(name)

    @staticmethod
    def _copied_value_(*, value: Any) -> Any:
        """
        :param value: A value a pattern states for a field.
        :return: The value, a pattern in it copied with :meth:`_pattern_copy_`.
        """
        if isinstance(value, Match):
            return value._pattern_copy_(replaced_values={})
        if isinstance(value, CollectionKind.ELEMENT_SEQUENCE.value):
            return type(value)(Match._copied_value_(value=element) for element in value)
        return value

    def _state_pattern_(self, *, kwargs: dict[str, Any]) -> Self:
        """
        :param kwargs: The values of the fields the pattern states; a field left to be
            generated is assigned ``...``.
        :return: This match, with the pattern stated.
        """
        self._kwargs_ = kwargs
        self._has_been_called = True
        return self

    @property
    def _unstated_fields_(self) -> list[FactoryParameter]:
        """
        The public parameters the factory of this match takes by name and its pattern
        does not state.
        """
        return [
            parameter
            for name, parameter in self._factory_parameters_.items()
            if parameter.is_public and name not in self._kwargs_
        ]

    def _state_fields_to_generate_(
        self,
        *,
        generation: UnstatedFieldGeneration,
        enclosing_treatment: UnstatedFieldTreatment | None = None,
        enclosing_types: tuple[type, ...] = (),
        enclosing_domains: tuple[ImpliedFieldDomainOfPatterns, ...] = (),
    ) -> None:
        """
        Leave every field this pattern and the patterns nested in it do not state, and
        that the generation generates, to be generated; a pattern whose fields were
        generated before is left as it is.

        :param generation: What generates the fields.
        :param enclosing_treatment: The treatment the pattern this one is nested in was
            generated under, which then holds for this one too.
        :param enclosing_types: The classes the patterns enclosing this one build.
        :param enclosing_domains: The domains the conditions of the patterns enclosing
            this one imply.
        """
        built_types = enclosing_types + (self._type_,)
        domains = (*self._implied_domains_, *enclosing_domains)
        if self._unstated_field_treatment_ is None:
            self._unstated_field_treatment_ = (
                enclosing_treatment or generation.unstated_field_treatment
            )
            self._state_generated_fields_(
                generation=generation, built_types=built_types, domains=domains
            )
        for nested_pattern in self._nested_patterns_:
            if generation.chooses_instance(pattern=nested_pattern):
                continue
            nested_pattern._state_fields_to_generate_(
                generation=generation,
                enclosing_treatment=self._unstated_field_treatment_,
                enclosing_types=built_types,
                enclosing_domains=domains,
            )

    def _state_generated_fields_(
        self,
        *,
        generation: UnstatedFieldGeneration,
        built_types: tuple[type, ...],
        domains: tuple[ImpliedFieldDomainOfPatterns, ...],
    ) -> None:
        """
        State every field this pattern does not state and that the generation generates
        as the generation's :meth:`~UnstatedFieldGeneration.value_to_generate`, and an
        optional field without a default that is not generated as ``None``. A field with
        an implied domain is always stated, as a variable over the domain.

        :param generation: What generates the fields.
        :param built_types: The classes this pattern and the patterns enclosing it
            build.
        :param domains: The domains the conditions of those patterns imply.
        :raises RequiredFieldsFormACycle: If a field without a default would be
            generated as a pattern of one of those classes.
        """
        for unstated_field in self._unstated_fields_:
            domains_of_field = [
                domain
                for domain in domains
                if domain.describes(pattern=self, unstated_field=unstated_field)
            ]
            if domains_of_field:
                self._state_generated_field_(
                    name=unstated_field.name,
                    value=Variable(
                        _type_=unstated_field.type_endpoint,
                        _domain_=[
                            value
                            for value in domains_of_field[0].domain.values
                            if all(
                                value in implied.domain.values
                                for implied in domains_of_field
                            )
                        ],
                    ),
                )
                self._generated_field_names_.add(unstated_field.name)
                continue
            is_generated = (
                unstated_field.name in self._fields_asked_for_
                or generation.generates(
                    unstated_field=unstated_field,
                    treatment=self._unstated_field_treatment_,
                )
            )
            refers_back_to_an_enclosing_pattern = (
                unstated_field.dataclass_type in built_types
            )
            if (
                is_generated
                and refers_back_to_an_enclosing_pattern
                and not unstated_field.can_be_omitted
            ):
                raise RequiredFieldsFormACycle(
                    owner_type=self._type_, field_name=unstated_field.name
                )
            if is_generated and not refers_back_to_an_enclosing_pattern:
                self._state_generated_field_(
                    name=unstated_field.name,
                    value=generation.value_to_generate(unstated_field=unstated_field),
                )
                self._generated_field_names_.add(unstated_field.name)
            elif unstated_field.is_required:
                self._state_generated_field_(name=unstated_field.name, value=None)

    def _state_generated_field_(self, *, name: str, value: Any) -> None:
        """
        :param name: The name of a field the pattern does not state.
        :param value: What is stated for the field to be generated, or ``None``, which is then
            stated for the field, in the conditions too if they were already built.
        """
        self._kwargs_[name] = value
        if self._resolved_:
            self._resolve_stated_value_(field_name=name, parent=self._parent_)

    def _stated_value_(self, *, field_name: str) -> StatedValue:
        """
        :param field_name: The name of a field the pattern states.
        :return: What the pattern states for the field.
        """
        value = self._kwargs_[field_name]
        if field_name in self._enumerated_set_types_:
            return EnumeratedSetPattern(
                elements=value,
                collection_type=self._enumerated_set_types_[field_name],
            )
        return StatedValue.from_value(value=value)

    @property
    def _nested_patterns_(self) -> Iterator[Match]:
        """
        The patterns this pattern states as the value of a field or as an element of
        one.
        """
        for field_name in self._kwargs_:
            for stated in self._stated_value_(field_name=field_name).values:
                if isinstance(stated, Match):
                    yield stated

    @property
    def _matches_copied_from_(self) -> Iterator[Match]:
        """
        This match, the match it is a copy of, the one that is a copy of, and so on.
        """
        match = self
        while match is not None:
            yield match
            match = match._copied_match_

    @property
    def _implied_domains_(self) -> list[ImpliedFieldDomainOfPatterns]:
        """
        The domains the :meth:`where` conditions imply for fields of the patterns nested
        in this one.
        """
        return [
            ImpliedFieldDomainOfPatterns.from_pattern(pattern=self, domain=domain)
            for domain in ImpliedFieldDomain.from_conditions(
                conditions=self._where_conditions_
            )
        ]

    @property
    def _where_conditions_beyond_stated_values_(self) -> list[ConditionType]:
        """
        The :meth:`where` conditions, without those that the values the pattern states
        for an implied domain already satisfy, and with a false literal for those that a
        value the pattern states violates.
        """
        remaining = []
        for conjunct in Where.split_conjunctions(conditions=self._where_conditions_):
            domain = ImpliedFieldDomain.from_condition(condition=conjunct)
            if domain is None:
                remaining.append(conjunct)
                continue
            domain_of_patterns = ImpliedFieldDomainOfPatterns.from_pattern(
                pattern=self, domain=domain
            )
            if domain_of_patterns.is_violated_by_stated_values():
                remaining.append(Literal(_value_=False))
            elif not domain_of_patterns.is_satisfied_by_stated_values():
                remaining.append(conjunct)
        return remaining

    def _patterns_at_(self, *, expression: SymbolicExpression) -> list[Match]:
        """
        :param expression: An expression for a part of the matched instance, reached by
            attributes, indices and variables over collections.
        :return: The patterns this pattern states for that part.
        """
        return [
            value
            for value in self._stated_values_at_(expression=expression)
            if isinstance(value, Match)
        ]

    def _stated_values_at_(self, *, expression: SymbolicExpression) -> list[Any]:
        """
        :param expression: An expression as :meth:`_patterns_at_` takes it.
        :return: The values this pattern states there, a collection as one value.
        """
        if self._is_symbolized_by_(expression=expression):
            return [self]
        return expression._values_stated_by_pattern_(pattern=self)

    def _is_symbolized_by_(self, *, expression: SymbolicExpression) -> bool:
        """
        :param expression: An expression.
        :return: Whether it stands for the instance this match describes, or the match
            this one is a copy of.
        """
        if self._copied_match_ is not None and self._copied_match_._is_symbolized_by_(
            expression=expression
        ):
            return True
        return expression._id_ in (
            self._variable_._id_,
            self._symbolic_expression_._id_,
        )

    def _elements_stated_at_(self, *, expression: SymbolicExpression) -> list[Any]:
        """
        :param expression: An expression as :meth:`_patterns_at_` takes it, for a
            collection.
        :return: The elements this pattern states for that collection, other than
            ``...``.
        """
        return [
            element
            for collection in self._stated_values_at_(expression=expression)
            for element in StatedValue.from_value(value=collection).values
        ]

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
        entity_ = MatchedEntity(_selected_variables_=(self._variable_,), _match_=self)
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
        for field_name in self._kwargs_:
            self._resolve_stated_value_(field_name=field_name, parent=parent)

    def _match_attribute_(
        self,
        *,
        parent: AbstractMatchExpression,
        attribute_name: str,
        assigned_value: Any,
        index_access: Any | None = None,
        ranges_over_elements: bool = False,
    ) -> AttributeMatch:
        """
        :param parent: The match whose variable owns the attribute.
        :param attribute_name: The name of the attribute.
        :param assigned_value: The value this pattern states for the attribute, or for
            the element of it.
        :param index_access: The index of the element the value is stated for.
        :param ranges_over_elements: Whether the value is stated for an element of the
            collection the attribute holds rather than for the attribute.
        :return: The resolved match of the attribute.
        """
        attribute_match = AttributeMatch(
            _parent_=parent,
            attribute_name=attribute_name,
            assigned_value=assigned_value,
            index_access=index_access,
            ranges_over_elements=ranges_over_elements,
        )
        attribute_match.resolve()
        return attribute_match

    def _resolve_stated_value_(self, *, field_name: str, parent: Match) -> None:
        """
        Resolve what the pattern states for a field into attribute matches of this match
        and their conditions.

        :param field_name: The name of the field.
        :param parent: The match whose variable owns the field.
        """
        resolved = self._stated_value_(field_name=field_name).resolve(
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

    @property
    def _domain_instances_(self) -> list[T]:
        """
        The instances of the matched type in the domain :meth:`from_` gave the match.
        """
        return list(_resolve_domain(self._type_, self._domain_))

    def _create_or_update_variable_(self):
        """
        Create the subject variable from this match's current type and domain, or, once
        it exists, update its domain in place: conditions built earlier, such as a
        recorded ``where``, reference that variable and keep it.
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
        :return: The constructed instance, to which the bindings bind the variable of
            this match from then on, as they do for every match nested in it.
        :raises UnboundPatternVariable: If the bindings do not bind a variable that
            states no value of its own.
        """
        self.resolve()
        built = self._factory_(
            **{
                keyword: self._construct_argument_from_bindings_(
                    keyword=keyword, bindings=bindings
                )
                for keyword in self._factory_keyword_arguments_
            }
        )
        instance = self._value_conversion_(built)
        bindings[self._variable_._id_] = instance
        return instance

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
        return self._stated_value_(field_name=keyword).construct_value(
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
            if isinstance(value, MatchAssignedValue) or StatedValue.is_left_open(
                value=value
            ):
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
        if self._is_factory_parameter_(keyword=keyword):
            return False
        return self._is_pattern_keyword_kept_out_of_construction_(
            matched_type=self._type_,
            keyword=keyword,
            value_type=value_type,
        )

    @staticmethod
    @lru_cache(maxsize=None)
    def _is_pattern_keyword_kept_out_of_construction_(
        *,
        matched_type: type,
        keyword: str,
        value_type: type,
    ) -> bool:
        """
        :param matched_type: The matched class.
        :param keyword: A keyword of the pattern the factory does not take.
        :param value_type: The type of the value the pattern gives for that keyword.
        :return: Whether that keyword is left out of construction, decided once per
            matched class, keyword and value type.
        """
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
        if StatedValue.is_left_open(value=self.assigned_value):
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
        return self.assigned_value._assigned_variable_(attribute_type=self._type_)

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
        return StatedValue.is_left_open(value=self.assigned_value)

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
            :attr:`~FactoryParameter.unset_value` of a generated field that they do not bind, in no
            field of its pattern either; else, for a nested match, the instance of its
            domain they bind its variable to, or one constructed from them; otherwise
            the value of the assigned variable evaluated under them.
        :raises UnboundPatternVariable: If the bindings do not bind the assigned
            variable and it states no value of its own.
        """
        if isinstance(self.assigned_value, Match):
            if (
                self.assigned_value._domain_ is not None
                and self.assigned_variable._id_ in bindings
            ):
                return bindings[self.assigned_variable._id_]
            if self._is_generated_field_the_bindings_leave_unbound(
                bound=any(
                    match.assigned_variable._id_ in bindings
                    for match in self.assigned_value._matches_with_variables_
                )
            ):
                return self._factory_parameter_.unset_value
            return self.assigned_value._construct_instance_from_bindings_(
                bindings=bindings
            )
        if self._is_generated_field_the_bindings_leave_unbound(
            bound=self.assigned_variable._id_ in bindings
        ):
            return self._factory_parameter_.unset_value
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
            a value of its own to keep: :attr:`~FactoryParameter.unset_value`, which
            needs the field to be optional.
        """
        return (
            self.attribute_name in self._stating_match_._generated_field_names_
            and not bound
            and self._factory_parameter_.can_be_omitted
        )

    @property
    def _factory_parameter_(self) -> FactoryParameter:
        """
        The parameter of the stating match's factory that this attribute is.
        """
        return self._stating_match_._factory_parameters_[self.attribute_name]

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

        stating_match = self._parent_.assigned_value
        if isclass(stating_match._factory_):
            return get_field_type_endpoint(
                stating_match._type_, self._variable_._attribute_name_
            )
        return get_type_hints_of_object(stating_match._factory_)[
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
