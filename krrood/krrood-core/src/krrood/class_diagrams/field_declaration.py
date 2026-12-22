"""
Declarations of a field read off the objects of a class, by the class itself or by one
of its association classes.
"""

from __future__ import annotations

from dataclasses import dataclass
from inspect import isclass

from typing_extensions import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from krrood.class_diagrams.class_diagram import HasAssociatedObject
    from krrood.class_diagrams.wrapped_field import WrappedField

# %% field declarations


@dataclass(kw_only=True, frozen=True)
class FieldDeclaration:
    """
    One declaration of a field read off the objects of a class: a field of the class
    itself or of one of its association classes.
    """

    wrapped_field: WrappedField
    """
    The field as the class that declares it holds it.
    """

    association: HasAssociatedObject | None
    """
    The relation from the association class that declares the field to the class it
    extends; ``None`` for a field of the class itself.
    """

    @property
    def is_declared_by_association(self) -> bool:
        """
        Whether the field is read off the associations of an object.
        """
        return self.association is not None

    @property
    def has_one_value(self) -> bool:
        """
        Whether reading the field off one object gives exactly one value, rather than
        one per association of the object.
        """
        return (
            self.association is None or self.association.has_one_per_associated_object
        )

    @property
    def field_type(self) -> Any:
        """
        The type of the field; the bound of a type parameter for a field typed by one,
        or :class:`object` for a parameter without a bound.
        """
        field_type = self.wrapped_field.resolved_type
        if not isinstance(field_type, TypeVar):
            return field_type
        if field_type.__bound__ is None:
            return object
        return field_type.__bound__

    def is_substitutable_for(self, *, other: FieldDeclaration) -> bool:
        """
        :param other: A declaration of the same field farther up the class hierarchy.
        :return: Whether reading this declaration gives what reading *other* promises:
            as many values, each of its type or a subtype.
        """
        if self.has_one_value != other.has_one_value:
            return False
        if self.field_type == other.field_type:
            return True
        return (
            isclass(self.field_type)
            and isclass(other.field_type)
            and issubclass(self.field_type, other.field_type)
        )
