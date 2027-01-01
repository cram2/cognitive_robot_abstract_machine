"""
Domains that conditions imply for a field of the values of a variable, and the patterns
whose fields they are the domains of.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING, Any, Iterable, Self

from krrood.class_diagrams.factory_parameter import FactoryParameter
from krrood.entity_query_language.core.base_expressions import SymbolicExpression
from krrood.entity_query_language.core.variable import ListedValues, Variable
from krrood.entity_query_language.operators.core_logical_operators import Implies
from krrood.entity_query_language.operators.logical_quantifiers import ForAll
from krrood.entity_query_language.query.operations import Where
from krrood.entity_query_language.query.recognized_conditions import (
    AttributeMembership,
    TypeCheck,
)
from krrood.entity_query_language.query.stated_values import StatedValue

if TYPE_CHECKING:
    from krrood.entity_query_language.factories import ConditionType
    from krrood.entity_query_language.query.match import Match

# %% domains implied by conditions


@dataclass(kw_only=True)
class ImpliedFieldDomain:
    """
    The values that a condition, such as ``implies(HasType(variable=step,
    types_=DrillStep), in_(step.tool, tools))``, allows for a field of the values of a
    variable that are of a type.
    """

    checked_variable: SymbolicExpression
    """
    The variable whose values of the type have the field.
    """

    checked_types: type | tuple[type, ...]
    """
    The type, or types, of the values that have the field.
    """

    field_name: str
    """
    The name of the field.
    """

    values: Iterable[Any]
    """
    The values the field may have.
    """

    @classmethod
    def from_conditions(cls, *, conditions: Iterable[ConditionType]) -> list[Self]:
        """
        :param conditions: Conditions that hold together, such as those of a
            :class:`~krrood.entity_query_language.query.operations.Where`.
        :return: The domain each of their conjuncts implies.
        """
        domains = (
            cls.from_condition(condition=conjunct)
            for conjunct in Where.split_conjunctions(conditions=conditions)
        )
        return [domain for domain in domains if domain is not None]

    @classmethod
    def from_condition(cls, *, condition: ConditionType) -> Self | None:
        """
        :param condition: A condition.
        :return: The domain, if the condition is that a type check implies a membership
            of a field of the checked variable in a literal collection, for one value or
            for all values of a variable; ``None`` for any other condition.
        """
        while isinstance(condition, ForAll):
            condition = condition.condition
        if not isinstance(condition, Implies):
            return None
        type_check = TypeCheck.from_condition(condition=condition.antecedent)
        membership = AttributeMembership.from_condition(condition=condition.consequent)
        if (
            type_check is None
            or membership is None
            or type_check.checked_variable._id_ != membership.attribute._child_._id_
        ):
            return None
        return cls(
            checked_variable=type_check.checked_variable,
            checked_types=type_check.checked_types,
            field_name=membership.attribute._attribute_name_,
            values=membership.collection,
        )

    def admits(self, *, value: Any) -> bool:
        """
        :param value: What a pattern states for the field.
        :return: Whether it stands only for values of this domain.
        """
        if isinstance(value, Variable) and isinstance(
            value._values_domain_, ListedValues
        ):
            return all(element in self.values for element in value._values_domain_)
        if StatedValue.is_left_open(value=value) or isinstance(
            value, SymbolicExpression
        ):
            return False
        return value in self.values

    def excludes(self, *, value: Any) -> bool:
        """
        :param value: What a pattern states for the field.
        :return: Whether it is a single value outside this domain.
        """
        if StatedValue.is_left_open(value=value) or isinstance(
            value, SymbolicExpression
        ):
            return False
        return value not in self.values


# %% domains of the fields of patterns


@dataclass(kw_only=True)
class ImpliedFieldDomainOfPatterns:
    """
    A domain that the conditions of a pattern imply, with the patterns nested in it
    whose field it is the domain of.
    """

    domain: ImpliedFieldDomain
    """
    The domain.
    """

    described_patterns: list[Match]
    """
    The patterns, stated for the checked variable and of the checked types, that have
    the field.
    """

    @classmethod
    def from_pattern(cls, *, pattern: Match, domain: ImpliedFieldDomain) -> Self:
        """
        :param pattern: The pattern whose conditions imply the domain.
        :param domain: The domain.
        :return: The domain with the patterns it describes.
        """
        return cls(
            domain=domain,
            described_patterns=[
                described
                for described in pattern._patterns_at_(
                    expression=domain.checked_variable
                )
                if issubclass(described._type_, domain.checked_types)
            ],
        )

    def describes(self, *, pattern: Match, unstated_field: FactoryParameter) -> bool:
        """
        :param pattern: A pattern.
        :param unstated_field: A field that pattern does not state.
        :return: Whether this is the domain of that field, which a collection has none
            of.
        """
        return (
            unstated_field.name == self.domain.field_name
            and not unstated_field.holds_collection
            and any(described is pattern for described in self.described_patterns)
        )

    def is_violated_by_stated_values(self) -> bool:
        """
        :return: Whether a described pattern states a single value outside the domain
            for the field, so that the condition holds for no instance.
        """
        return any(
            self.domain.excludes(
                value=described._kwargs_.get(self.domain.field_name, ...)
            )
            for described in self.described_patterns
        )

    def is_satisfied_by_stated_values(self) -> bool:
        """
        :return: Whether every described pattern states only values of the domain for
            the field, so that the condition holds for every instance.
        """
        return all(
            self.domain.admits(
                value=described._kwargs_.get(self.domain.field_name, ...)
            )
            for described in self.described_patterns
        )
