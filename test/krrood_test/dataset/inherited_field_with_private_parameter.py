"""
A dataclass that inherits a field from a mixin of another module and takes a private
parameter, whose module does not import the type of the inherited field.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .inherited_field_declaration import HasInheritedProperties

# %% class inheriting the field


@dataclass(kw_only=True)
class ObjectWithInheritedField(HasInheritedProperties):
    """
    An object whose constructor's annotations do not resolve in this module alone.
    """

    mass: float = 1.0
    """
    The mass of the object.
    """

    _is_tracked_: bool = field(default=True, repr=False)
    """
    Whether the object is tracked, set only by its owner.
    """
