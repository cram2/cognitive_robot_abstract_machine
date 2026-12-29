"""
Enumerations whose members are instances of a dataclass they mix in, written as
instances of that dataclass even when it takes its fields by keyword only.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum, EnumType
from types import NotImplementedType

from typing_extensions import Any, Self

from krrood.patterns.exceptions import (
    MemberValueNotAnInstanceError,
    MixedInDataclassMissingError,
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
        Check that every member is an instance of the mixed-in dataclass.

        Members are built before this check, since an exception raised while
        :class:`~enum.EnumType` builds them reaches the caller rebuilt from its message.

        :raises MixedInDataclassMissingError: If the enumeration has members but mixes
            in no dataclass.
        :raises MemberValueNotAnInstanceError: If a member is written as something other
            than an instance of that dataclass.
        """
        if not cls.__members__:
            return
        dataclass_type = cls.mixed_in_dataclass
        if dataclass_type is None:
            raise MixedInDataclassMissingError(enumeration=cls)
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
    An enumeration whose members are instances of the dataclass mixed in before it, each
    written as an instance of that dataclass:

    .. code-block:: python

        class PredefinedTypeface(Typeface, DataclassInstanceEnum):
            DEJAVU = Typeface(sans_serif="DejaVu Sans", monospace="DejaVu Sans Mono")

    A member holds the fields of the instance written for it, which is its
    :attr:`~enum.Enum.value`, and compares and hashes as the dataclass does, so a value
    read back from storage turns into its member and a member serves as a dataclass
    field's default.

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

    def __eq__(self, other: object) -> bool | NotImplementedType:
        """
        Compare as the mixed-in dataclass does, with any instance of it rather than only
        one of the member's own class.

        :param other: The object to compare with.
        :return: Whether *other* holds the member's current values of the fields the
            dataclass compares; :data:`NotImplemented` if the dataclass defines no
            equality or *other* is not an instance of it.
        """
        dataclass_type = type(self).mixed_in_dataclass
        if not dataclass_type.__dataclass_params__.eq or not isinstance(
            other, dataclass_type
        ):
            return NotImplemented
        compared_names = [
            dataclass_field.name
            for dataclass_field in fields(dataclass_type)
            if dataclass_field.compare
        ]
        return tuple(getattr(self, name) for name in compared_names) == tuple(
            getattr(other, name) for name in compared_names
        )

    def __hash__(self) -> int:
        """
        Hash as the mixed-in dataclass does, so a member and an equal instance are one
        key; by the member's name where the dataclass is not hashable.
        """
        dataclass_hash = type(self).mixed_in_dataclass.__hash__
        if dataclass_hash is None:
            return Enum.__hash__(self)
        return dataclass_hash(self)
