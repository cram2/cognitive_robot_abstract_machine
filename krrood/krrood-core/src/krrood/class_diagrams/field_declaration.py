"""
Declarations of a field read off the objects of a class, by the class itself or by one
of its association classes.
"""

from __future__ import annotations

from dataclasses import dataclass
from inspect import isclass

from typing_extensions import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from krrood.class_diagrams.class_diagram import WrappedClass
    from krrood.class_diagrams.wrapped_field import WrappedField

# %% field declarations


@dataclass(kw_only=True, frozen=True)
class FieldDeclaration:
    """
    One declaration of a field read off the objects of a class: a declaration of the
    class itself or of one of its association classes.
    """

    declaring_class: WrappedClass
    """
    The class that declares the field.
    """

    field_name: str
    """
    The name of the field.
    """

    wrapped_field: WrappedField | None
    """
    The field the declaring class declares; ``None`` for a member that is no field, such
    as a method.
    """

    is_declared_by_association: bool
    """
    Whether the declaring class is an association class, whose field is read off the
    associations of an object.
    """

    has_one_value: bool
    """
    Whether reading the field off one object gives exactly one value, rather than one
    per association of the object.
    """

    @property
    def field_type(self) -> Any:
        """
        The type of the field; ``None`` for a member that is no field.
        """
        if self.wrapped_field is None:
            return None
        return self.wrapped_field.resolved_type

    def is_substitutable_for(self, *, other: FieldDeclaration) -> bool:
        """
        :param other: A declaration of the same field farther up the class hierarchy.
        :return: Whether reading this declaration gives what reading *other* promises:
            as many values, each of its type or a subtype.
        """
        if self.has_one_value != other.has_one_value:
            return False
        if self.field_type is not None and self.field_type == other.field_type:
            return True
        return (
            isclass(self.field_type)
            and isclass(other.field_type)
            and issubclass(self.field_type, other.field_type)
        )
