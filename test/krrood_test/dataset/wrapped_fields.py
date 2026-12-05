"""
Classes that hold a field of a class, and the classes whose fields they hold.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood.class_diagrams.wrapped_field import WrappedField

# %% classes whose fields are held


@dataclass(kw_only=True)
class FieldOwner:
    """
    A class with a field that another class refers to.
    """

    contents: list[int] = field(default_factory=list)
    """
    The field that is referred to.
    """


@dataclass(kw_only=True)
class InheritedFieldOwner(FieldOwner):
    """
    A subclass that inherits the field of :class:`FieldOwner` unchanged.
    """


# %% classes that hold a field


@dataclass(kw_only=True)
class FieldReference:
    """
    Holds a field of a class.
    """

    referenced_field: WrappedField
    """
    The field that is held.
    """
