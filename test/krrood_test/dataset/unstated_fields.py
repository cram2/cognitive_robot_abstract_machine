"""
Classes whose fields a pattern leaves unstated: enum fields a generative backend can
enumerate, fields with and without defaults, and a factory that is no dataclass.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

# %% classes with unstated fields


class Colour(enum.Enum):
    """
    The colour of a lamp.
    """

    RED = enum.auto()
    GREEN = enum.auto()


@dataclass(kw_only=True)
class Lamp:
    """
    A lamp whose colour has no default and whose brightness and label have one.
    """

    colour: Colour
    """
    The colour of the light.
    """

    brightness: float = 1.0
    """
    How bright the lamp shines.
    """

    label: str = "lamp"
    """
    The label printed on the lamp.
    """


@dataclass(kw_only=True)
class DefaultColouredLamp:
    """
    A lamp whose colour has a default.
    """

    colour: Colour = Colour.RED
    """
    The colour of the light.
    """


@dataclass(kw_only=True)
class Bulb:
    """
    A bulb whose wattage has no default.
    """

    watts: float
    """
    The power the bulb draws.
    """


@dataclass(kw_only=True)
class LampShelf:
    """
    A shelf with a lamp on it.
    """

    lamp: Lamp
    """
    The lamp on the shelf.
    """

    colour: Colour
    """
    The colour of the shelf.
    """


class Torch:
    """
    A torch built by a constructor of its own rather than as a dataclass.
    """

    def __init__(self, colour: Colour = Colour.RED) -> None:
        self._colour = colour

    @property
    def colour(self) -> Colour:
        """
        The colour of the light.
        """
        return self._colour


@dataclass(kw_only=True)
class LitShelf:
    """
    A shelf whose lamp has a default.
    """

    lamp: Lamp = field(default_factory=lambda: Lamp(colour=Colour.GREEN))
    """
    The lamp on the shelf.
    """

    colour: Colour
    """
    The colour of the shelf.
    """


# %% classes with optional parts


@dataclass(kw_only=True)
class Shade:
    """
    A lampshade.
    """

    colour: Colour
    """
    The colour of the shade.
    """


@dataclass(kw_only=True)
class ShadedLamp:
    """
    A lamp that may have a shade, and has none unless one is given.
    """

    colour: Colour
    """
    The colour of the light.
    """

    shade: Shade | None = None
    """
    The shade over the lamp.
    """


@dataclass(kw_only=True)
class MountedLamp:
    """
    A lamp whose shade has to be given, as a shade or as none.
    """

    shade: Shade | None
    """
    The shade over the lamp.
    """


@dataclass(kw_only=True)
class ChainedLamp:
    """
    A lamp that may be wired to a next lamp of its own kind.
    """

    colour: Colour
    """
    The colour of the light.
    """

    next_lamp: ChainedLamp | None = None
    """
    The lamp wired after this one.
    """


@dataclass(kw_only=True)
class PairedLamp:
    """
    A lamp that is always paired with another lamp of its own kind.
    """

    partner: PairedLamp
    """
    The lamp this one is paired with.
    """
