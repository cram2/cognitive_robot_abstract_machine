"""
Collections whose elements have no order: lights hung on a rack as a set, and the same
lights in a row as a list.
"""

from __future__ import annotations

import collections.abc
import enum
from dataclasses import dataclass, field

from sortedcontainers import SortedSet

# %% lights in a collection without order


class LightColour(enum.Enum):
    """
    The colour of a light.
    """

    RED = enum.auto()
    BLUE = enum.auto()


@dataclass(kw_only=True, eq=False)
class Light:
    """
    A light, distinct from every other light even of the same colour.
    """

    colour: LightColour
    """
    The colour of the light.
    """


@dataclass(kw_only=True, eq=False)
class LightRack:
    """
    A rack whose lights have no order.
    """

    lights: set[Light] = field(default_factory=set)
    """
    The lights hung on the rack.
    """


@dataclass(kw_only=True, eq=False)
class FrozenLightRack:
    """
    A rack whose lights have no order and are fixed once it is built.
    """

    lights: frozenset[Light] = field(default_factory=frozenset)
    """
    The lights hung on the rack.
    """


@dataclass(kw_only=True, eq=False)
class SortedLightRack:
    """
    A rack whose lights are kept as a sorted set, which is still a set without the order
    of a sequence.
    """

    lights: SortedSet[Light] = field(default_factory=SortedSet)
    """
    The lights hung on the rack.
    """


@dataclass(kw_only=True, eq=False)
class LightShelf:
    """
    A shelf whose lights are declared as any set, without naming its class.
    """

    lights: collections.abc.Set[Light] = field(default_factory=frozenset)
    """
    The lights standing on the shelf.
    """


@dataclass(kw_only=True, eq=False)
class LightSwitch:
    """
    A switch whose lights are given by their numbers.
    """

    light_numbers: set[int] = field(default_factory=set)
    """
    The numbers of the lights the switch turns on, counted from zero.
    """


@dataclass(kw_only=True, eq=False)
class LightRow:
    """
    A row of lights, in order.
    """

    lights: list[Light] = field(default_factory=list)
    """
    The lights of the row, from left to right.
    """
