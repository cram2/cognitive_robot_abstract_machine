"""
The lower and upper corner of an axis-aligned region, and positions within it.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import Generic, TypeVar

from krrood.patterns.interface import Interface
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

# %% the corners of an axis-aligned region

T = TypeVar("T")


class BoundsInterface(Generic[T], SubClassSafeGeneric, Interface):
    """
    The lower and upper corner of an axis-aligned region.
    """

    lower: T
    """
    The corner with the smallest coordinate on every axis.
    """

    upper: T
    """
    The corner with the largest coordinate on every axis.
    """


@dataclass(kw_only=True)
class Bounds(BoundsInterface[T]):
    """
    The lower and upper corner of an axis-aligned region, stored as given.
    """

    lower: T
    """
    The corner with the smallest coordinate on every axis.
    """

    upper: T
    """
    The corner with the largest coordinate on every axis.
    """

    def denormalize(self, *, normalized_value: float) -> T:
        """
        :param normalized_value: A position relative to the bounds, ``0`` at
            :attr:`lower` and ``1`` at :attr:`upper`.
        :return: The value at that position; the inverse of :meth:`normalize`.
        """
        return self.lower + normalized_value * (self.upper - self.lower)

    def normalize(self, *, value: T) -> T:
        """
        :param value: A value.
        :return: Its position relative to the bounds, ``0`` at :attr:`lower` and ``1``
            at :attr:`upper`.
        """
        return (value - self.lower) / (self.upper - self.lower)
