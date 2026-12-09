"""
Physical and digital quantities: amounts kept apart by their unit, and how fast they flow.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from numbers import Integral

from typing_extensions import Generic, Self, TypeVar

from krrood.exceptions import MathOperationOnDifferentQuantityTypes
from krrood.patterns.classproperty import classproperty
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

# %% quantities

MagnitudeType = TypeVar("MagnitudeType", int, float)
"""
The kind of number a :class:`Quantity` counts its unit in.
"""


@dataclass(kw_only=True, order=True)
class Quantity(Generic[MagnitudeType], SubClassSafeGeneric):
    """
    An amount of one unit, which only adds to, subtracts from, divides by and compares
    with an amount of the same quantity.
    """

    magnitude: MagnitudeType
    """
    How many of the quantity's unit it is.
    """

    @classmethod
    def nearest(cls, *, magnitude: float) -> Self:
        """
        :param magnitude: How many of the unit, possibly a fraction.
        :return: The amount of that many units, to the nearest whole unit if the
            quantity counts in whole numbers.
        """
        magnitude_type = cls.get_type_of_generic_parameter(parameter=MagnitudeType)
        if issubclass(magnitude_type, Integral):
            return cls(magnitude=round(magnitude))
        return cls(magnitude=magnitude_type(magnitude))

    def scaled(self, *, factor: float) -> Self:
        """
        :param factor: What to multiply the amount by.
        :return: The amount that many times over.
        """
        return self.nearest(magnitude=self.magnitude * factor)

    def __add__(self, other: Self) -> Self:
        """
        :param other: An amount of the same quantity.
        :return: The two amounts together.
        :raises MathOperationOnDifferentQuantityTypes: If the other amount is of another
            quantity.
        """
        self.ensure_same_quantity(other=other)
        return type(self)(magnitude=self.magnitude + other.magnitude)

    def __sub__(self, other: Self) -> Self:
        """
        :param other: An amount of the same quantity.
        :return: What is left of this amount once the other is taken away.
        :raises MathOperationOnDifferentQuantityTypes: If the other amount is of another
            quantity.
        """
        self.ensure_same_quantity(other=other)
        return type(self)(magnitude=self.magnitude - other.magnitude)

    def __truediv__(self, other: Self) -> float:
        """
        :param other: An amount of the same quantity.
        :return: How many times the other amount fits into this one.
        :raises MathOperationOnDifferentQuantityTypes: If the other amount is of another
            quantity.
        """
        self.ensure_same_quantity(other=other)
        return self.magnitude / other.magnitude

    def ensure_same_quantity(self, *, other: Quantity) -> None:
        """
        :param other: Another amount.
        :raises MathOperationOnDifferentQuantityTypes: If it is of another quantity than
            this one.
        """
        if type(other) is not type(self):
            raise MathOperationOnDifferentQuantityTypes(first=self, second=other)


@dataclass(kw_only=True, order=True)
class DataSize(Quantity[int]):
    """
    An amount of data, such as a file takes on disk, counted in bits.
    """

    @classproperty
    def bits_per_byte(cls) -> int:
        """
        How many bits make a byte.
        """
        return 8

    @classmethod
    def from_bytes(cls, *, count: float) -> Self:
        """
        :param count: How many bytes, possibly a fraction.
        :return: That amount of data, to the nearest bit.
        """
        return cls.nearest(magnitude=count * cls.bits_per_byte)

    @property
    def whole_bytes(self) -> int:
        """
        How many whole bytes the amount fills, leaving out the bits of a byte begun.
        """
        return self.magnitude // self.bits_per_byte


# %% rates

QuantityType = TypeVar("QuantityType", bound=Quantity)
"""
The quantity a :class:`Rate` measures the flow of.
"""


@dataclass(kw_only=True)
class Rate(Generic[QuantityType], SubClassSafeGeneric):
    """
    How much of a quantity flows in each second.
    """

    amount_per_second: QuantityType
    """
    The amount that flows in one second.
    """

    @classmethod
    def filling(cls, *, amount: QuantityType, duration: timedelta) -> Self:
        """
        :param amount: An amount.
        :param duration: How long it may take to flow.
        :return: The rate at which exactly that amount flows in that time.
        """
        return cls(amount_per_second=amount.scaled(factor=1 / duration.total_seconds()))

    def accumulated_amount(self, *, duration: timedelta) -> QuantityType:
        """
        :param duration: How long it flows.
        :return: The amount that flows in that time.
        """
        return self.amount_per_second.scaled(factor=duration.total_seconds())

    def scaled(self, *, factor: float) -> Self:
        """
        :param factor: What to multiply the rate by.
        :return: The rate that many times over.
        """
        return type(self)(
            amount_per_second=self.amount_per_second.scaled(factor=factor)
        )


@dataclass(kw_only=True)
class BitRate(Rate[DataSize]):
    """
    How much data flows in each second, such as a stream of a video takes.
    """
