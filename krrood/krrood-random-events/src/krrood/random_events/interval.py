"""
Intervals of real numbers and the sigma algebra they form.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field, InitVar
from typing_extensions import Self, Iterable, Dict, Any, Tuple, Union, Optional

from krrood.random_events import random_events_lib as rl

from krrood.random_events import sigma_algebra


class Bound(enum.IntEnum):
    """
    Enumerates the possible bounds for an interval.
    """

    CLOSED = 0
    """
    Represents a closed bound, i.

    e. the element is included from the interval.
    """

    OPEN = 1
    """
    Represents an open bound, i.

    e. the element is excluded in the interval.
    """

    def to_border_type(self) -> rl.BorderType:
        """
        :return: The border type the C++ library names this bound with.
        """
        return rl.BorderType(self.value)


@dataclass(eq=False, kw_only=True)
class SimpleInterval(sigma_algebra.AbstractSimpleSet):
    """
    A simple interval, the convex hull of two points.

    A simple interval is a value: setting a bound replaces the C++ object it wraps, so
    intervals that share that object keep theirs.

    .. attention::
        Use :py:func:`from_data` class method to create a simple interval from a dictionary, do not use the constructor directly.
    """

    cpp_object: rl.SimpleInterval = field(
        default_factory=lambda: rl.SimpleInterval(
            0.0, 0.0, rl.BorderType.OPEN, rl.BorderType.OPEN
        )
    )
    """
    The C++ simple interval, which holds the bounds and their types.
    """

    @classmethod
    def from_data(
        cls,
        *,
        lower: float = 0,
        upper: float = 0,
        left: Bound = Bound.OPEN,
        right: Bound = Bound.OPEN,
    ) -> Self:
        instance = cls.__new__(cls)
        instance.cpp_object = rl.SimpleInterval(
            lower, upper, left.to_border_type(), right.to_border_type()
        )
        return instance

    @property
    def lower(self) -> float:
        """
        :return: The lower bound of the interval.
        """
        return self.cpp_object.lower

    @lower.setter
    def lower(self, value: float) -> None:
        """
        Replace the C++ object with one that has the new lower bound.

        :param value: The new lower bound.
        """
        self.cpp_object = rl.SimpleInterval(
            value, self.upper, self.cpp_object.left, self.cpp_object.right
        )

    @property
    def upper(self) -> float:
        """
        :return: The upper bound of the interval.
        """
        return self.cpp_object.upper

    @upper.setter
    def upper(self, value: float) -> None:
        """
        Replace the C++ object with one that has the new upper bound.

        :param value: The new upper bound.
        """
        self.cpp_object = rl.SimpleInterval(
            self.lower, value, self.cpp_object.left, self.cpp_object.right
        )

    @property
    def left(self) -> Bound:
        """
        :return: The bound type of the lower bound.
        """
        return Bound(self.cpp_object.left.value)

    @left.setter
    def left(self, value: Bound) -> None:
        """
        Replace the C++ object with one that has the new bound type of the lower bound.

        :param value: The new bound type of the lower bound.
        """
        self.cpp_object = rl.SimpleInterval(
            self.lower, self.upper, value.to_border_type(), self.cpp_object.right
        )

    @property
    def right(self) -> Bound:
        """
        :return: The bound type of the upper bound.
        """
        return Bound(self.cpp_object.right.value)

    @right.setter
    def right(self, value: Bound) -> None:
        """
        Replace the C++ object with one that has the new bound type of the upper bound.

        :param value: The new bound type of the upper bound.
        """
        self.cpp_object = rl.SimpleInterval(
            self.lower, self.upper, self.cpp_object.left, value.to_border_type()
        )

    @classmethod
    def _from_cpp(cls, *, cpp_object: rl.SimpleInterval) -> Self:
        instance = cls.__new__(cls)
        instance.cpp_object = cpp_object
        return instance

    def as_composite_set(self) -> Interval:
        return Interval.from_simple_sets(self)

    def is_singleton(self) -> bool:
        """
        # TODO: fix this when random_events_lib is fixed :return: True if the interval
        is a singleton (contains only one value), False otherwise.
        """
        return (
            self.lower == self.upper
            and self.left == Bound.CLOSED
            and self.right == Bound.CLOSED
        )

    def contains(self, *, item: float) -> bool:
        return (
            self.lower < item < self.upper
            or (self.lower == item and self.left == Bound.CLOSED)
            or (self.upper == item and self.right == Bound.CLOSED)
        )

    @property
    def size(self) -> float:
        """
        :return: The length this interval spans, which is zero for a singleton and
            infinite when the interval is unbounded.
        """
        if self.is_empty():
            return 0.0
        return self.upper - self.lower

    def non_empty_to_string(self) -> str:
        left_bracket = "[" if self.left == Bound.CLOSED else "("
        right_bracket = "]" if self.right == Bound.CLOSED else ")"
        return f"{left_bracket}{self.lower}, {self.upper}{right_bracket}"

    def to_json(self) -> dict[str, Any]:
        return {
            **super().to_json(),
            "lower": self.lower,
            "upper": self.upper,
            "left": self.left.name,
            "right": self.right.name,
        }

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs) -> Self:
        return cls.from_data(
            lower=data["lower"],
            upper=data["upper"],
            left=Bound[data["left"]],
            right=Bound[data["right"]],
        )

    def verbalize(self, *, unit: str = "", significant_digits: int = 4) -> str:
        """
        :param unit: The unit the bounds are measured in, written after them.
        :param significant_digits: How many significant digits each bound is written
            with.
        :return: The interval in words: its single value for a singleton, else its
            bounds as "lower to upper", followed by ``unit``.
        """
        lower = f"{self.lower:.{significant_digits}g}"
        upper = f"{self.upper:.{significant_digits}g}"
        numbers = lower if lower == upper else f"{lower} to {upper}"
        return f"{numbers} {unit}" if unit else numbers

    def center(self) -> float:
        """
        :return: The center point of the interval
        """
        return (self.lower + self.upper) / 2

    def nearest_contained_value(self, *, value: float) -> float:
        """
        :param value: Any value.
        :return: The value of this interval nearest to the given one. An excluded end
            has no nearest value inside, so the next representable value past it stands
            in for it.
        """
        if value <= self.lower:
            if self.left == Bound.OPEN:
                return math.nextafter(self.lower, math.inf)
            return self.lower
        if value >= self.upper:
            if self.right == Bound.OPEN:
                return math.nextafter(self.upper, -math.inf)
            return self.upper
        return value

    def contained_integers(self) -> Iterable[int]:
        """
        :return: Yield integers contained in the interval
        """
        rounded_lower = math.ceil(self.lower)
        if rounded_lower == self.lower and self.left == Bound.OPEN:
            rounded_lower += 1

        rounded_upper = math.floor(self.upper)
        if rounded_upper == self.upper and self.right == Bound.OPEN:
            rounded_upper -= 1

        yield from range(rounded_lower, rounded_upper + 1)

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Self:
        return SimpleInterval._from_cpp(cpp_object=self.cpp_object)


@dataclass(eq=False, kw_only=True)
class Interval(sigma_algebra.AbstractCompositeSet):
    """
    Represents an interval.

    An interval is a union of simple intervals.

    A simplified interval is an interval where adjacent simple intervals are merged.

    .. attention::
        Use :py:func:`from_simple_sets` class method to create an interval from a list of simple intervals, do not use the constructor directly.
    """

    cpp_object: rl.Interval = field(default_factory=lambda: rl.Interval())
    simple_set_example: SimpleInterval = field(init=False)

    @classmethod
    def from_simple_sets(
        cls, *simple_sets: tuple[SimpleInterval, ...] | SimpleInterval
    ) -> Self:
        """
        Create an interval from a list of simple intervals.

        :param simple_sets: The simple intervals that make up the interval.
        :return: The interval.
        """
        instance = cls.__new__(cls)
        instance.simple_set_example = SimpleInterval.from_data()
        if not isinstance(simple_sets, tuple):
            simple_sets = (simple_sets,)
        instance.cpp_object = rl.Interval(
            {simple_set.cpp_object for simple_set in simple_sets}
        )
        return instance

    @classmethod
    def _from_cpp(cls, *, cpp_object: rl.Interval) -> Self:
        instance = cls.__new__(cls)
        instance.simple_set_example = SimpleInterval.from_data()
        instance.cpp_object = cpp_object
        return instance

    def is_singleton(self):
        """
        :return: True if the interval is a singleton (contains only one value), False otherwise.
        """
        return len(self.simple_sets) == 1 and self.simple_sets[0].is_singleton()

    def contained_integers(self) -> Iterable[int]:
        """
        :return: Yield integers contained in the interval
        """
        for simple_set in sorted(self.simple_sets):
            yield from simple_set.contained_integers()


def open(left: float, right: float) -> Interval:
    """
    Creates an open interval.

    :param left: The left bound of the interval.
    :param right: The right bound of the interval.
    :return: The open interval.
    """
    return Interval._from_cpp(cpp_object=rl.open(left, right))


def closed(left: float, right: float) -> Interval:
    """
    Creates a closed interval.

    :param left: The left bound of the interval.
    :param right: The right bound of the interval.
    :return: The closed interval.
    """
    return Interval._from_cpp(cpp_object=rl.closed(left, right))


def open_closed(left: float, right: float) -> Interval:
    """
    Creates an open-closed interval.

    :param left: The left bound of the interval.
    :param right: The right bound of the interval.
    :return: The open-closed interval.
    """
    return Interval._from_cpp(cpp_object=rl.open_closed(left, right))


def closed_open(left: float, right: float) -> Interval:
    """
    Creates a closed-open interval.

    :param left: The left bound of the interval.
    :param right: The right bound of the interval.
    :return: The closed-open interval.
    """
    return Interval._from_cpp(cpp_object=rl.closed_open(left, right))


def singleton(value: float) -> Interval:
    """
    Creates a singleton interval.

    :param value: The value of the interval.
    :return: The singleton interval.
    """
    return Interval._from_cpp(cpp_object=rl.singleton(value))


def reals() -> Interval:
    """
    Creates the set of real numbers.

    :return: The set of real numbers.
    """
    return Interval._from_cpp(cpp_object=rl.reals())
