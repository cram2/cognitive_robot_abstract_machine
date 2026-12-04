"""
The errors raised while reading an ontology and while keeping its facts on Python
objects.
"""

from __future__ import annotations

from dataclasses import dataclass

import rdflib
from typing_extensions import TYPE_CHECKING

from krrood.exceptions import DataclassException

if TYPE_CHECKING:
    from krrood.entity_query_language.predicate import Symbol
    from krrood.ontomatic.property_descriptor.property_descriptor import (
        PropertyDescriptor,
    )


@dataclass(kw_only=True)
class UnMonitoredContainerTypeForDescriptor(Exception):
    """
    Raised when a descriptor is used on a field with a container type that is not
    monitored (i.e., is not a subclass of MonitoredContainer).

    This happens when your type hint of the field is using a container type that is not
    supported.
    """

    clazz: type
    """
    The class whose field uses the container type.
    """

    field_name: str
    """
    The name of the field.
    """

    container_type: type
    """
    The container type that is not monitored.
    """

    def __post_init__(self):
        """
        Set the message from the class, field and container type.
        """
        super().__init__(
            f"Unmonitored container type '{self.container_type.__name__}' used for field '{self.field_name}' "
            f"in class '{self.clazz.__name__}'."
        )


@dataclass(kw_only=True)
class DescriptorNotDeclaredForDomain(DataclassException):
    """
    Raised when neither a class nor any class it inherits fields from declares a field
    managed by a descriptor type.
    """

    descriptor_type: type
    """
    The descriptor type.
    """

    domain_type: type
    """
    The class without such a field.
    """

    def error_message(self) -> str:
        return (
            f"No field of {self.domain_type.__name__} is managed by "
            f"{self.descriptor_type.__name__}."
        )

    def suggest_correction(self) -> str:
        return (
            f"Declare the field on {self.domain_type.__name__} or on a class it inherits from, "
            f"and assign a {self.descriptor_type.__name__} to it."
        )


@dataclass(kw_only=True)
class RangeIsNotASymbol(DataclassException):
    """
    Raised when the values of a field managed by a descriptor are not of a symbol type,
    so the field relates no symbols.
    """

    descriptor_type: type
    """
    The descriptor type.
    """

    range_type: type
    """
    The type of the values of the field.
    """

    def error_message(self) -> str:
        return (
            f"The values of the field managed by {self.descriptor_type.__name__} are "
            f"of {self.range_type.__name__}, which is not a Symbol."
        )

    def suggest_correction(self) -> str:
        return (
            f"Give the field a type that inherits from Symbol, or do not manage it "
            f"with {self.descriptor_type.__name__}."
        )


@dataclass(kw_only=True)
class NoObjectOfIndividualDeclaresProperty(DataclassException):
    """
    Raised when a fact is stored for an individual none of whose objects, its root role
    taker and its roles, has the field of the property.
    """

    individual_object: Symbol
    """
    An object of the individual.
    """

    property_descriptor_class: type[PropertyDescriptor]
    """
    The property of the fact.
    """

    def error_message(self) -> str:
        return (
            f"No object of the individual of {self.individual_object!r} declares the "
            f"property {self.property_descriptor_class.__name__}."
        )

    def suggest_correction(self) -> str:
        return (
            f"Give the individual a role, or a class, that declares a field managed by "
            f"{self.property_descriptor_class.__name__}."
        )


@dataclass(kw_only=True)
class AmbiguousDescribedClass(DataclassException):
    """
    Raised when an anonymous class expression is declared under, or over, more than one
    named class, so it describes no single class.
    """

    class_expression_name: str
    """
    The name given to the anonymous class expression.
    """

    candidates: list[str]
    """
    The names of the named classes the expression could describe.
    """

    def error_message(self) -> str:
        return (
            f"The class expression {self.class_expression_name} describes more than "
            f"one named class: {', '.join(self.candidates)}."
        )

    def suggest_correction(self) -> str:
        return (
            "Declare the class expression under, or over, a single named class, or "
            "state it once for each class it describes."
        )


@dataclass(kw_only=True)
class UnsupportedClassExpression(DataclassException):
    """
    Raised when a blank node is named as an anonymous class expression but is none of
    the kinds of class expression known to the converter.
    """

    node: rdflib.BNode
    """
    The blank node.
    """

    predicates: list[rdflib.URIRef]
    """
    The predicates stated on the blank node.
    """

    def error_message(self) -> str:
        return (
            f"The blank node {self.node} is no known kind of anonymous class "
            f"expression; it states {', '.join(map(str, self.predicates))}."
        )

    def suggest_correction(self) -> str:
        return (
            "Name only blank nodes that are anonymous class expressions, or add a "
            "subclass of ClassExpression for this kind."
        )
