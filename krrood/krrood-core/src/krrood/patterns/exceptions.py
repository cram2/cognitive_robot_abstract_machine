"""
The exceptions the patterns raise.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING, Any, Callable, TypeVar

from krrood.exceptions import DataclassException, DomainModellingSkillIssue

if TYPE_CHECKING:
    from krrood.patterns.dataclass_association_with_delegation import (
        FieldDeclaration,
    )


@dataclass(kw_only=True)
class DelegatedFactoryMethodError(DataclassException):
    """
    Raised when a factory method of an associated object is invoked through an
    association that delegates to it, which would return a bare object of the associated
    type and silently drop the association.
    """

    association_type: type
    """
    The association type the factory method was accessed through.
    """

    associated_type: type
    """
    The type of the associated object, which declares the factory method.
    """

    method_name: str
    """
    The name of the delegated factory method.
    """

    def error_message(self) -> str:
        return (
            f"{self.associated_type.__name__}.{self.method_name}() is a factory method; "
            f"calling it through {self.association_type.__name__} would build a bare "
            f"{self.associated_type.__name__} and drop the association."
        )

    def suggest_correction(self) -> str:
        return (
            f"Either override {self.method_name}() on {self.association_type.__name__} "
            f"to return a proper association, or call it on the associated object."
        )


@dataclass(kw_only=True)
class AssociationFieldNotDeclaredError(DataclassException):
    """
    Raised when assigning a name that an association with delegation does not declare as
    one of its own fields.

    Assignments target the association itself and only its declared fields may be set,
    so a write cannot silently shadow an attribute of the associated object.
    """

    association_type: type
    """
    The association class the assignment was attempted on.
    """

    attribute_name: str
    """
    The name that was assigned.
    """

    def error_message(self) -> str:
        return (
            f"{self.association_type.__name__} declares no field named "
            f"'{self.attribute_name}', and an association can only assign its own "
            f"declared fields."
        )

    def suggest_correction(self) -> str:
        return (
            f"Declare '{self.attribute_name}' as a field on "
            f"{self.association_type.__name__}, or assign it on the associated object."
        )


@dataclass(kw_only=True)
class TypeVariableWithoutBound(DataclassException):
    """
    Raised when the type of an associated object is read from a class that leaves it a
    type variable without a bound.
    """

    type_variable: TypeVar
    """
    The type variable the class leaves unbound.
    """

    def error_message(self) -> str:
        return f"The type variable {self.type_variable} has no bound."

    def suggest_correction(self) -> str:
        return "Bind the type variable to a class, or give it a bound."


@dataclass(kw_only=True)
class SeveralClassesForOneDomainClass(DomainModellingSkillIssue):
    """
    Raised when two classes of a family that allows one class per domain class are bound
    to the same domain class.
    """

    family: type
    """
    The family the classes belong to.
    """

    domain_class: type
    """
    The domain class both are bound to.
    """

    claimants: tuple[type, ...]
    """
    The classes bound to it.
    """

    def error_message(self) -> str:
        names = ", ".join(claimant.__name__ for claimant in self.claimants)
        return (
            f"{names} are all {self.family.__name__} classes of "
            f"{self.domain_class.__name__}, which may have only one."
        )

    def suggest_correction(self) -> str:
        return (
            f"Keep one {self.family.__name__} class of {self.domain_class.__name__}, or "
            f"bind the others to subclasses of it."
        )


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
            f"{self.nearer.declaring_class.__name__}.{self.nearer.field_name} hides "
            f"{self.farther.declaring_class.__name__}.{self.farther.field_name} on "
            f"{self.associated_class.__name__}, but does not give as many values of "
            f"the same type or a subtype."
        )

    def suggest_correction(self) -> str:
        return (
            f"Give {self.nearer.declaring_class.__name__}.{self.nearer.field_name} a "
            f"subtype of the type of "
            f"{self.farther.declaring_class.__name__}.{self.farther.field_name} and the "
            f"same kind of association, or rename it."
        )


@dataclass(kw_only=True)
class UnmemoizableOwnerError(DataclassException):
    """
    Raised when a memoized call's owner cannot hold a cache.

    A memoization cache lives exactly as long as the object whose results it caches, so
    an owner whose lifetime cannot be observed has nowhere to keep one.
    """

    owner: Any
    """
    The receiver of the memoized call.
    """

    function_name: str
    """
    The name of the memoized function that was called.
    """

    def error_message(self) -> str:
        return (
            f"{self.function_name}() was called on a {type(self.owner).__name__}, which cannot be "
            f"weakly referenced and therefore cannot own a memoization cache."
        )

    def suggest_correction(self) -> str:
        return (
            f"Memoize on an object whose lifetime can be tracked, or cache "
            f"{self.function_name}() with functools.lru_cache instead."
        )


@dataclass(kw_only=True)
class KeywordNamesNoFactoryParameter(DataclassException, TypeError):
    """
    Raised when a keyword argument given for construction names no parameter of the
    factory it is given to, which would otherwise be lost without a trace.
    """

    factory: Callable[..., Any]
    """
    The factory the keyword argument was given to.
    """

    keyword: str
    """
    The keyword argument that names no parameter of the factory.
    """

    def error_message(self) -> str:
        return (
            f"{self.factory.__qualname__} has no parameter named {self.keyword!r}, so it "
            f"cannot be constructed with it."
        )

    def suggest_correction(self) -> str:
        parameter_names = ", ".join(inspect.signature(self.factory).parameters)
        return (
            f"Check the spelling of {self.keyword!r}; the parameters of "
            f"{self.factory.__qualname__} are: {parameter_names}."
        )


@dataclass(kw_only=True)
class AmbiguousRuleError(DataclassException):
    """
    Two or more rules of a family are equally specific for the same subject, a collision
    that would otherwise resolve silently by registration order.

    Surfaced as an error so an accidental overlap is caught rather than masked.
    """

    subject: Any
    """
    What the rules were asked about when the collision occurred.
    """

    candidates: list[type]
    """
    The equally specific rule classes that collided.
    """

    def error_message(self) -> str:
        names = ", ".join(sorted(candidate.__name__ for candidate in self.candidates))
        return f"{names} are equally specific for {self.subject!r}."

    def suggest_correction(self) -> str:
        return (
            "Make the colliding guards mutually exclusive, or have one rule subclass the other "
            "to declare it the more-specific special case."
        )


@dataclass(kw_only=True)
class InterfaceInstantiationError(DataclassException, TypeError):
    """
    Raised when an interface itself is instantiated instead of a class implementing it.
    """

    interface: type
    """
    The interface that was instantiated.
    """

    def error_message(self) -> str:
        return f"{self.interface.__name__} is an interface and cannot be instantiated."

    def suggest_correction(self) -> str:
        return f"Instantiate a subclass that implements {self.interface.__name__}."


@dataclass(kw_only=True)
class MissingInterfaceAttributesError(DataclassException, TypeError):
    """
    Raised when a class that implements all of its abstract methods is defined without
    providing every attribute its interfaces declare.
    """

    implementation: type
    """
    The class that was defined.
    """

    attributes: tuple[str, ...]
    """
    The declared attributes the class does not provide.
    """

    def error_message(self) -> str:
        return (
            f"{self.implementation.__name__} does not provide the attributes "
            f"{', '.join(self.attributes)} that its interfaces declare."
        )

    def suggest_correction(self) -> str:
        return (
            f"Declare {', '.join(self.attributes)} on "
            f"{self.implementation.__name__} as fields or properties."
        )


@dataclass(kw_only=True)
class NoGenericError(DataclassException, TypeError):
    """
    Raised when the generic argument of a class cannot be determined.

    The class inherits a generic base without binding its type parameter.
    """

    clazz: type
    """
    The class whose generic argument is missing.
    """

    def error_message(self) -> str:
        return f"Cannot determine the generic argument of {self.clazz}."

    def suggest_correction(self) -> str:
        return "did you forget to parameterise the generic base class?"


@dataclass(kw_only=True)
class DerivedGenericParameterConflictError(DataclassException, TypeError):
    """
    Raised when a class binds a derived type parameter, through another of its bases, to
    a type that the type bound to the parameter's source contradicts.
    """

    clazz: type
    """
    The class that was defined.
    """

    parameter: Any
    """
    The derived type parameter bound twice.
    """

    bound_type: Any
    """
    The type another base binds :attr:`parameter` to.
    """

    derived_type: Any
    """
    The type read for :attr:`parameter` from the type bound to its source.
    """

    def error_message(self) -> str:
        return (
            f"{self.clazz.__name__} binds {self.parameter} to {self.bound_type}, but its "
            f"source type binds it to {self.derived_type}."
        )

    def suggest_correction(self) -> str:
        return (
            f"Leave {self.parameter} unbound on {self.clazz.__name__}'s other bases, or "
            f"bind it to {self.derived_type} or a base of it."
        )


@dataclass(kw_only=True)
class MixedInDataclassMissingError(DataclassException, TypeError):
    """
    Raised when an enumeration of dataclass instances mixes in no dataclass.
    """

    enumeration: type
    """
    The enumeration that was defined.
    """

    def error_message(self) -> str:
        return f"{self.enumeration.__name__} mixes in no dataclass whose instances its members could be."

    def suggest_correction(self) -> str:
        return (
            f"Mix a dataclass in before the enumeration base, as in "
            f"class {self.enumeration.__name__}(MyDataclass, DataclassInstanceEnum)."
        )


@dataclass(kw_only=True)
class MemberValueNotAnInstanceError(DataclassException, TypeError):
    """
    Raised when a member of an enumeration of dataclass instances is written as
    something other than an instance of the dataclass the enumeration mixes in.
    """

    enumeration: type
    """
    The enumeration that was defined.
    """

    member_value: Any
    """
    The value written for the member.
    """

    dataclass_type: type
    """
    The dataclass the enumeration mixes in.
    """

    def error_message(self) -> str:
        return (
            f"A member of {self.enumeration.__name__} is written as {self.member_value!r}, "
            f"not as an instance of {self.dataclass_type.__name__}."
        )

    def suggest_correction(self) -> str:
        return (
            f"Write the member as {self.dataclass_type.__name__}(...), passing its "
            f"fields by keyword."
        )
