"""
The exceptions the class diagrams raise.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from krrood.exceptions import DataclassException, DomainModellingSkillIssue

if TYPE_CHECKING:
    from krrood.class_diagrams.field_declaration import FieldDeclaration


@dataclass(kw_only=True)
class ClassIsUnMappedInClassDiagram(DataclassException):
    """
    Raised when a class is not mapped in the class diagram.
    """

    class_: type
    """
    The class that is not mapped in the class diagram.
    """

    def error_message(self) -> str:
        return f"Class {self.class_} is not mapped in the class diagram"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class MissingContainedTypeOfContainer(DataclassException):
    """
    Raised when a container type is missing its contained type.

    For example, List without a specified type.
    """

    class_: type
    """
    The class that is missing the contained type.
    """

    field_name: str
    """
    The name of the field that is missing the contained type.
    """

    container_type: type
    """
    The container type that is missing its contained type.
    """

    def error_message(self) -> str:
        return (
            f"Container type {self.container_type} is missing its contained type"
            f" for field '{self.field_name}' of class {self.class_}, please specify it."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class CouldNotResolveType(DataclassException):
    """
    Raised when a type cannot be resolved.
    """

    type_name: str
    """
    The name of the type that could not be resolved.
    """

    error: Exception | None = None
    """
    The exception that was raised when resolving the type.
    """

    extra_information: str = ""
    """
    Additional information about the error.
    """

    def error_message(self) -> str:
        return f"Could not resolve type {self.type_name}.\n{self.extra_information}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class MockedClassInstantiationError(DataclassException):
    """
    Raised when an attempt is made to instantiate a MockedClass.
    """

    def error_message(self) -> str:
        return "MockedClass cannot be instantiated directly"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class FactoryMethodDecoratorError(DataclassException):
    """
    Raised when ``@factory_method`` does not wrap a ``classmethod``.

    The decorator records the factory through Python's ``__set_name__`` descriptor hook,
    which a ``classmethod`` does not forward to the object it wraps. The marker must
    therefore be the outermost decorator, applied above ``@classmethod``; any other
    placement would skip registration silently, so it is rejected here instead.
    """

    decorated_name: str
    """
    The name of the function the marker was applied to.
    """

    def error_message(self) -> str:
        return f"@factory_method was applied to {self.decorated_name!r}, which is not a classmethod"

    def suggest_correction(self) -> str:
        return "Apply @factory_method as the outermost decorator, directly above @classmethod."


@dataclass(kw_only=True)
class ArgumentsPassableOnlyByPosition(DataclassException):
    """
    Raised when a call has to be written with keyword arguments alone, but some of its
    arguments go to parameters that take them only by position.
    """

    parameters: inspect.Signature
    """
    The parameters of the callee.
    """

    parameter_names: tuple[str, ...]
    """
    The parameters that received arguments they take only by position.
    """

    def error_message(self) -> str:
        return (
            f"The parameters {', '.join(self.parameter_names)} of {self.parameters} "
            f"take their arguments only by position, so the call cannot be written "
            f"with keyword arguments alone."
        )

    def suggest_correction(self) -> str:
        return (
            "Let these parameters take their arguments by name: remove the '/' marker "
            "or replace '*args' by named parameters."
        )


@dataclass(kw_only=True)
class FieldIsUnMappedInClassDiagram(DataclassException):
    """
    Raised when a class in the class diagram has no field of a given name.
    """

    class_: type
    """
    The class that has no such field.
    """

    field_name: str
    """
    The name of the field it does not have.
    """

    def error_message(self) -> str:
        return (
            f"Class {self.class_} has no field {self.field_name!r} in the class diagram"
        )

    def suggest_correction(self) -> str:
        return "Name a field the class declares, or add the class that declares it to the class diagram."


@dataclass(kw_only=True)
class SeveralAssociationsDeclareField(DomainModellingSkillIssue):
    """
    Raised when several unrelated classes of associations with one class declare the
    same field, which leaves reading that field off an object of the class ambiguous.
    """

    associated_class: type
    """
    The class the associations are associated with.
    """

    field_name: str
    """
    The name of the field they all declare.
    """

    association_classes: tuple[type, ...]
    """
    The classes of associations that declare it.
    """

    def error_message(self) -> str:
        names = ", ".join(
            association_class.__name__ for association_class in self.association_classes
        )
        return (
            f"{names} all declare {self.field_name} for "
            f"{self.associated_class.__name__}, so it is unclear which one to read."
        )

    def suggest_correction(self) -> str:
        return (
            f"Rename {self.field_name} in all but one of them, or read it from the "
            f"association you mean."
        )


@dataclass(kw_only=True)
class AssociationFieldNeverRead(DomainModellingSkillIssue):
    """
    Raised when an association class declares a field that the class it is associated
    with declares itself, so the field of the association is never read off its objects.
    """

    associated_class: type
    """
    The class that declares the field itself.
    """

    field_name: str
    """
    The name of the field.
    """

    association_class: type
    """
    The association class that declares it too.
    """

    def error_message(self) -> str:
        return (
            f"{self.association_class.__name__}.{self.field_name} is never read off a "
            f"{self.associated_class.__name__}, which declares {self.field_name} itself."
        )

    def suggest_correction(self) -> str:
        return f"Rename {self.field_name} in {self.association_class.__name__}."


@dataclass(kw_only=True)
class AssociationFieldNotSubstitutable(DomainModellingSkillIssue):
    """
    Raised when a field read off the objects of a class is declared nearer to the class,
    by the class or one of its association classes, in a way that is not substitutable
    for its declaration farther up the class hierarchy.
    """

    associated_class: type
    """
    The class the field is read off.
    """

    nearer: FieldDeclaration
    """
    The declaration nearer to the class, which is read.
    """

    farther: FieldDeclaration
    """
    The declaration farther up the class hierarchy, which it hides.
    """

    def error_message(self) -> str:
        return (
            f"{self.nearer.wrapped_field.clazz.name}.{self.nearer.wrapped_field.name} hides "
            f"{self.farther.wrapped_field.clazz.name}.{self.farther.wrapped_field.name} on "
            f"{self.associated_class.__name__}, but does not give as many values of "
            f"the same type or a subtype."
        )

    def suggest_correction(self) -> str:
        return (
            f"Give {self.nearer.wrapped_field.clazz.name}.{self.nearer.wrapped_field.name} a "
            f"subtype of the type of "
            f"{self.farther.wrapped_field.clazz.name}.{self.farther.wrapped_field.name} and the "
            f"same kind of association, or rename it."
        )


@dataclass(kw_only=True)
class AssociationFieldClashesWithMember(DomainModellingSkillIssue):
    """
    Raised when a field of an association class and a member of the same name that is no
    field, such as a method, hide one another along the class hierarchy of the class the
    field is read off.
    """

    associated_class: type
    """
    The class the field is read off.
    """

    field_name: str
    """
    The name of the field and of the member.
    """

    association_class: type
    """
    The association class that declares the field.
    """

    member_class: type
    """
    The class that declares the member.
    """

    def error_message(self) -> str:
        return (
            f"{self.association_class.__name__}.{self.field_name} is a field and "
            f"{self.member_class.__name__}.{self.field_name} is no field, so reading "
            f"{self.field_name} off a {self.associated_class.__name__} gives neither "
            f"what the other promises."
        )

    def suggest_correction(self) -> str:
        return (
            f"Rename {self.field_name} in {self.association_class.__name__} or in "
            f"{self.member_class.__name__}."
        )


@dataclass(kw_only=True)
class AssociationFieldNarrowedByRedeclaration(DomainModellingSkillIssue):
    """
    Raised when an association class, a role or a derived association, declares a field
    that an association class farther up the class hierarchy of the classes they extend
    declares too, with another type that no type parameter accounts for.
    """

    associated_class: type
    """
    The class the field is read off.
    """

    nearer: FieldDeclaration
    """
    The declaration of the association class nearer to the class.
    """

    farther: FieldDeclaration
    """
    The declaration of the association class farther up the class hierarchy.
    """

    def error_message(self) -> str:
        return (
            f"{self.nearer.wrapped_field.clazz.name}.{self.nearer.wrapped_field.name} "
            f"redeclares "
            f"{self.farther.wrapped_field.clazz.name}.{self.farther.wrapped_field.name} "
            f"on {self.associated_class.__name__} with another type."
        )

    def suggest_correction(self) -> str:
        return (
            f"Make {self.farther.wrapped_field.clazz.name} generic with respect to the "
            f"type of {self.farther.wrapped_field.name}: type the field by a type "
            f"parameter, inherit Generic and SubClassSafeGeneric, and bind the parameter "
            f"in each association class instead of declaring the field again."
        )
