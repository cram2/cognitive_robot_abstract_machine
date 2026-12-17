"""
Domains that the conditions of a pattern imply for the fields of the parts it builds.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING, Any, Self

from krrood.class_diagrams.factory_parameter import FactoryParameter
from krrood.entity_query_language.core.base_expressions import SymbolicExpression
from krrood.entity_query_language.core.mapped_variable import Attribute
from krrood.entity_query_language.core.variable import (
    InstantiatedVariable,
    ListedValues,
    Literal,
    Variable,
)
from krrood.entity_query_language.operators.comparator import Comparator
from krrood.entity_query_language.operators.core_logical_operators import Implies
from krrood.entity_query_language.operators.logical_quantifiers import ForAll
from krrood.entity_query_language.predicate import HasType
from krrood.entity_query_language.utils import is_iterable

if TYPE_CHECKING:
    from krrood.entity_query_language.query.match import Match

# %% domains implied by conditions


@dataclass(kw_only=True)
class ImpliedDomain:
    """
    The values that a condition of a pattern, such as ``HasType(variable=step,
    types_=GraspStep) >> in_(step.gripper, grippers)``, allows for a field of the parts
    that are of a type.
    """

    pattern: Match
    """
    The pattern the condition is stated for.
    """

    part: SymbolicExpression
    """
    The expression for the parts of the pattern the condition is about.
    """

    part_type: type | tuple[type, ...]
    """
    The type, or types, of the parts that have the field.
    """

    field_name: str
    """
    The name of the field.
    """

    values: list[Any]
    """
    The values the field may have.
    """

    @classmethod
    def from_condition(
        cls, *, pattern: Match, condition: SymbolicExpression
    ) -> Self | None:
        """
        :param pattern: The pattern the condition is stated for.
        :param condition: A condition on instances of the pattern.
        :return: The domain, if the condition is that a type check implies a membership
            of a field of the checked part in a literal collection, for one part or for
            all values of a variable; ``None`` for any other condition.
        """
        while isinstance(condition, ForAll):
            condition = condition.condition
        if not isinstance(condition, Implies):
            return None
        type_check, membership = condition.antecedent, condition.consequent
        is_type_check = (
            isinstance(type_check, InstantiatedVariable)
            and isinstance(type_check._factory_, type)
            and issubclass(type_check._factory_, HasType)
        )
        is_membership_of_a_field = (
            isinstance(membership, Comparator)
            and membership.operation is operator.contains
            and isinstance(membership.left, Literal)
            and is_iterable(membership.left._value_)
            and isinstance(membership.right, Attribute)
        )
        if not is_type_check or not is_membership_of_a_field:
            return None
        part = type_check._child_variables_["variable"]
        part_type = type_check._child_variables_["types_"]
        if (
            not isinstance(part_type, Literal)
            or part._id_ != membership.right._child_._id_
        ):
            return None
        return cls(
            pattern=pattern,
            part=part,
            part_type=part_type._value_,
            field_name=membership.right._attribute_name_,
            values=list(membership.left._value_),
        )

    @property
    def described_patterns(self) -> list[Match]:
        """
        The patterns of the parts that have the field.
        """
        return [
            part
            for part in self.pattern._patterns_at_(expression=self.part)
            if issubclass(part._type_, self.part_type)
        ]

    def describes(self, *, pattern: Match, unstated_field: FactoryParameter) -> bool:
        """
        :param pattern: The pattern of a part.
        :param unstated_field: A field that pattern does not state.
        :return: Whether this is the domain of that field, which a collection has none
            of.
        """
        return (
            unstated_field.name == self.field_name
            and not unstated_field.holds_collection
            and any(described is pattern for described in self.described_patterns)
        )

    def is_satisfied_by_stated_values(self) -> bool:
        """
        :return: Whether every part that has the field states only values of this domain
            for it, so that the condition holds for every instance of the pattern.
        """
        return all(
            self._is_stated_within(value=part._kwargs_.get(self.field_name, ...))
            for part in self.described_patterns
        )

    def _is_stated_within(self, *, value: Any) -> bool:
        """
        :param value: What a pattern states for the field.
        :return: Whether it stands only for values of this domain.
        """
        if isinstance(value, Variable) and isinstance(
            value._values_domain_, ListedValues
        ):
            return all(element in self.values for element in value._values_domain_)
        if value is ... or isinstance(value, SymbolicExpression):
            return False
        return value in self.values
