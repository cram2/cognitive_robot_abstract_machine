"""
The exceptions the patterns raise.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

from typing_extensions import Any, Callable

from krrood.exceptions import DataclassException


@dataclass(kw_only=True)
class DelegatedFactoryMethodError(DataclassException):
    """
    Raised when a role-taker factory method is invoked through a role.

    A factory classmethod constructs an instance of the role taker, so delegating it
    through a role would return a bare role taker and silently drop the role. The call
    is refused to keep that mistake loud instead of quiet.
    """

    role_type: type
    """
    The role type the factory method was accessed through.
    """

    taker_type: type
    """
    The role-taker type that declares the factory method.
    """

    method_name: str
    """
    The name of the delegated factory method.
    """

    def error_message(self) -> str:
        return (
            f"{self.taker_type.__name__}.{self.method_name}() is a factory method; calling it "
            f"through {self.role_type.__name__} would build a bare {self.taker_type.__name__} and "
            f"drop the role."
        )

    def suggest_correction(self) -> str:
        return (
            f"Either override {self.method_name}() on {self.role_type.__name__} to return a "
            f"proper role, or call it on the role taker explicitly via .role_taker or "
            f".root_persistent_entity."
        )


@dataclass(kw_only=True)
class RoleAttributeNotDeclaredError(DataclassException):
    """
    Raised when assigning a name that the role does not declare as one of its own
    fields.

    Assignments target the role itself and only its declared fields may be set, so a
    write cannot silently shadow a role-taker attribute.
    """

    role_type: type
    """
    The role class the assignment was attempted on.
    """

    attribute_name: str
    """
    The name that was assigned.
    """

    def error_message(self) -> str:
        return (
            f"{self.role_type.__name__} declares no field named '{self.attribute_name}', and a "
            f"role can only assign its own declared fields."
        )

    def suggest_correction(self) -> str:
        return (
            f"Declare '{self.attribute_name}' as a field on {self.role_type.__name__}, or assign "
            f"through .role_taker to change the underlying entity."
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
            f"Mix a frozen dataclass in before the enumeration base, as in "
            f"class {self.enumeration.__name__}(MyDataclass, DataclassInstanceEnum)."
        )


@dataclass(kw_only=True)
class MixedInDataclassNotFrozenError(DataclassException, TypeError):
    """
    Raised when an enumeration of dataclass instances mixes in a dataclass that is not
    frozen, whose members could then be changed.
    """

    enumeration: type
    """
    The enumeration that was defined.
    """

    dataclass_type: type
    """
    The dataclass the enumeration mixes in.
    """

    def error_message(self) -> str:
        return (
            f"{self.enumeration.__name__} mixes in {self.dataclass_type.__name__}, "
            f"which is not frozen."
        )

    def suggest_correction(self) -> str:
        return f"Declare {self.dataclass_type.__name__} with @dataclass(frozen=True)."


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
