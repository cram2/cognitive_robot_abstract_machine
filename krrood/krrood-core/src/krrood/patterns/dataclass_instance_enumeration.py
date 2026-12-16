"""
Enumerations whose members are instances of a frozen dataclass they mix in, written as
instances of that dataclass even when it takes its fields by keyword only.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum, EnumType

from typing_extensions import Any, Self

from krrood.patterns.exceptions import (
    MemberValueNotAnInstanceError,
    MixedInDataclassMissingError,
    MixedInDataclassNotFrozenError,
)

# %% metaclass


class DataclassInstanceEnumType(EnumType):
    """
    The metaclass of :class:`DataclassInstanceEnum`.

    It places the member construction, equality and hashing of
    :class:`DataclassInstanceEnum` ahead of the mixed-in dataclass's own in every
    subclass, which a base class alone cannot do, since the dataclass precedes it in the
    method resolution order.
    """

    def __new__(
        metacls,
        cls: str,
        bases: tuple[type, ...],
        classdict: dict[str, Any],
        **keyword_arguments: Any,
    ) -> DataclassInstanceEnumType:
        """
        Build an enumeration as :meth:`enum.EnumType.__new__` does, and for a subclass
        of :class:`DataclassInstanceEnum`, validate its members once they are built.
        """
        if not any(isinstance(base, DataclassInstanceEnumType) for base in bases):
            return super().__new__(metacls, cls, bases, classdict, **keyword_arguments)
        for method_name in ("__init__", "__eq__", "__hash__"):
            classdict[method_name] = DataclassInstanceEnum.__dict__[method_name]
        enumeration = super().__new__(
            metacls, cls, bases, classdict, **keyword_arguments
        )
        enumeration.validate_members()
        return enumeration

    @property
    def mixed_in_dataclass(cls) -> type | None:
        """
        The dataclass whose instances the members are: the first dataclass in the method
        resolution order that is not an enumeration itself, if there is one.
        """
        return next(
            (
                base
                for base in cls.__mro__
                if is_dataclass(base) and not issubclass(base, Enum)
            ),
            None,
        )

    def validate_members(cls) -> None:
        """
        Check that every member is an instance of a frozen mixed-in dataclass.

        Members are built before this check, since an exception raised while
        :class:`~enum.EnumType` builds them reaches the caller rebuilt from its message.

        :raises MixedInDataclassMissingError: If the enumeration has members but mixes
            in no dataclass.
        :raises MixedInDataclassNotFrozenError: If the dataclass it mixes in is not
            frozen.
        :raises MemberValueNotAnInstanceError: If a member is written as something other
            than an instance of that dataclass.
        """
        if not cls.__members__:
            return
        dataclass_type = cls.mixed_in_dataclass
        if dataclass_type is None:
            raise MixedInDataclassMissingError(enumeration=cls)
        if not dataclass_type.__dataclass_params__.frozen:
            raise MixedInDataclassNotFrozenError(
                enumeration=cls, dataclass_type=dataclass_type
            )
        for member in cls:
            if not isinstance(member.value, dataclass_type):
                raise MemberValueNotAnInstanceError(
                    enumeration=cls,
                    member_value=member.value,
                    dataclass_type=dataclass_type,
                )


# %% enumeration of dataclass instances


class DataclassInstanceEnum(Enum, metaclass=DataclassInstanceEnumType):
    """
    An enumeration whose members are instances of the frozen dataclass mixed in before
    it, each written as an instance of that dataclass:

    .. code-block:: python

        class PredefinedTypeface(Typeface, DataclassInstanceEnum):
            DEJAVU = Typeface(sans_serif="DejaVu Sans", monospace="DejaVu Sans Mono")

    A member holds the fields of the instance written for it, which is its
    :attr:`~enum.Enum.value`. It equals and hashes as that instance, so a value read back
    from storage turns into its member and a member serves as a dataclass field's default.

    .. warning:: :func:`dataclasses.replace` cannot build a member; replace fields on the
        member's :attr:`~enum.Enum.value` instead, which gives a plain instance.
    """

    def __new__(cls, instance: Any) -> Self:
        """
        :param instance: The instance of the mixed-in dataclass written for the member.
        :return: The member, holding the fields of *instance*, with *instance* as its
            value; :meth:`DataclassInstanceEnumType.validate_members` refuses it if
            *instance* is not an instance of the mixed-in dataclass.
        """
        member = object.__new__(cls)
        member._value_ = instance
        dataclass_type = cls.mixed_in_dataclass
        if dataclass_type is None or not isinstance(instance, dataclass_type):
            return member
        for dataclass_field in fields(dataclass_type):
            object.__setattr__(
                member, dataclass_field.name, getattr(instance, dataclass_field.name)
            )
        return member

    def __init__(self, instance: Any) -> None:
        """
        Leave the member as :meth:`__new__` built it, instead of passing *instance* to
        the dataclass's own initializer, which takes the fields rather than an instance.

        :param instance: The instance of the mixed-in dataclass written for the member.
        """

    def __eq__(self, other: object) -> bool:
        """
        :param other: The object to compare with.
        :return: Whether *other* equals the instance this member was written as.
        """
        return self.value == other

    def __hash__(self) -> int:
        """
        Hash as the instance this member was written as, so a member and that instance
        are one key.
        """
        return hash(self.value)
