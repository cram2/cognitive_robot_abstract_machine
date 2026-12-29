"""
A mixin that declares a field whose type its own module defines.

Mirrors a mixin of semantic annotations whose field type the modules of the classes
inheriting it do not import.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# %% mixin declaring the field


@dataclass(kw_only=True)
class InheritedProperty:
    """
    A property attached to an object through the mixin.
    """

    label: str = ""
    """
    What the property says about the object.
    """


@dataclass(kw_only=True)
class HasInheritedProperties:
    """
    Declares a field typed with :class:`InheritedProperty`, a name only this module binds.
    """

    inherited_properties: list[InheritedProperty] = field(default_factory=list)
    """
    The properties attached to the object.
    """
