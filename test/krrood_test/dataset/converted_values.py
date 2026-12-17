"""
A class whose objects are derived from the objects of another class by an alternative
constructor.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import Self

from .derived_attributes import Rectangle


@dataclass(kw_only=True)
class RectangleOutline:
    """
    The boundary of a rectangle, which the rectangle does not keep.
    """

    perimeter: float
    """
    The length of the boundary.
    """

    @classmethod
    def from_instance(cls, *, instance: Rectangle) -> Self:
        """
        :param instance: A rectangle.
        :return: The boundary of the rectangle.
        """
        return cls(perimeter=2 * (instance.width + instance.height))
