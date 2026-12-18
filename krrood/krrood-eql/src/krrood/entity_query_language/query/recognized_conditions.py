"""
Conditions of a known shape, recognised in a condition expression so that their operands
can be read.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass

from typing_extensions import Any, Iterable, Self

from krrood.entity_query_language.core.base_expressions import SymbolicExpression
from krrood.entity_query_language.core.mapped_variable import Attribute
from krrood.entity_query_language.core.variable import InstantiatedVariable, Literal
from krrood.entity_query_language.operators.comparator import Comparator
from krrood.entity_query_language.predicate import HasType
from krrood.entity_query_language.utils import is_iterable

# %% type checks


@dataclass(kw_only=True)
class TypeCheck:
    """
    A :class:`~krrood.entity_query_language.predicate.HasType` condition with literal
    types.
    """

    checked_variable: SymbolicExpression
    """
    The expression whose values are checked.
    """

    checked_types: type | tuple[type, ...]
    """
    The type, or types, a value has to be of.
    """

    @classmethod
    def from_condition(cls, *, condition: SymbolicExpression) -> Self | None:
        """
        :param condition: A condition.
        :return: The type check it is, or ``None`` if it is none with literal types.
        """
        if not (
            isinstance(condition, InstantiatedVariable)
            and isinstance(condition._factory_, type)
            and issubclass(condition._factory_, HasType)
        ):
            return None
        checked_types = condition._child_variables_["types_"]
        if not isinstance(checked_types, Literal):
            return None
        return cls(
            checked_variable=condition._child_variables_["variable"],
            checked_types=checked_types._value_,
        )


# %% memberships


@dataclass(kw_only=True)
class AttributeMembership:
    """
    A condition that an attribute is an element of a literal collection, stated with
    :func:`~krrood.entity_query_language.factories.in_` or
    :func:`~krrood.entity_query_language.factories.contains`.
    """

    attribute: Attribute
    """
    The attribute that is an element of the collection.
    """

    collection: Iterable[Any]
    """
    The collection.
    """

    @classmethod
    def from_condition(cls, *, condition: SymbolicExpression) -> Self | None:
        """
        :param condition: A condition.
        :return: The membership it is, or ``None`` if it is none of an attribute in a
            literal collection.
        """
        if not (
            isinstance(condition, Comparator)
            and condition.operation is operator.contains
            and isinstance(condition.left, Literal)
            and is_iterable(condition.left._value_)
            and isinstance(condition.right, Attribute)
        ):
            return None
        return cls(attribute=condition.right, collection=condition.left._value_)
