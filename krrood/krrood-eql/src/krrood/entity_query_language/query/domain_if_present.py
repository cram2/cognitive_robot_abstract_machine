"""
Domains of fields that a generated instance may or may not have.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import Any

from krrood.class_diagrams.factory_parameter import FactoryParameter
from krrood.entity_query_language.core.mapped_variable import Attribute
from krrood.entity_query_language.core.variable import (
    Variable,
    is_attribute_of_variable,
)
from krrood.entity_query_language.exceptions import (
    DomainOfCollectionField,
    InvalidFieldOfDomain,
)

# %% domains of fields that may be present


@dataclass(kw_only=True)
class DomainIfPresent:
    """
    The objects a field is chosen among in every generated instance of its class, and of
    the subclasses, that a pattern builds; a pattern that builds none is unaffected.
    """

    attribute: Attribute
    """
    The field, as an attribute of a variable of the class that has it.
    """

    domain: tuple[Any, ...]
    """
    The objects the field is chosen among.
    """

    def __post_init__(self) -> None:
        """
        :raises InvalidFieldOfDomain: If :attr:`attribute` is not an attribute of a
            variable.
        """
        if not is_attribute_of_variable(self.attribute):
            raise InvalidFieldOfDomain(stated_field=self.attribute)

    def describes(self, *, unstated_field: FactoryParameter, built_type: type) -> bool:
        """
        :param unstated_field: A field a pattern does not state.
        :param built_type: The class the pattern builds.
        :return: Whether this is the domain of that field.
        """
        return unstated_field.name == self.attribute._attribute_name_ and issubclass(
            built_type, self.attribute._owner_class_
        )

    def variable_of(self, *, unstated_field: FactoryParameter) -> Variable:
        """
        :param unstated_field: A field this is the domain of.
        :return: A variable of its own over the domain, so every instance chooses
            independently.
        :raises DomainOfCollectionField: If the field holds a collection, which is not
            one of the objects.
        """
        if unstated_field.holds_collection:
            raise DomainOfCollectionField(
                owner_type=self.attribute._owner_class_, field_name=unstated_field.name
            )
        return Variable(_type_=unstated_field.type_endpoint, _domain_=self.domain)
