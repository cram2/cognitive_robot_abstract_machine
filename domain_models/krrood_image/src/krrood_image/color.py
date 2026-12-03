"""
Colours, stored as hue, saturation and value with an independent opacity.
"""

from __future__ import annotations

import re
from colorsys import hsv_to_rgb, rgb_to_hsv
from dataclasses import astuple, dataclass
from enum import Enum

import numpy as np
from typing_extensions import Self, Sequence

from krrood.patterns.classproperty import classproperty
from krrood_image.exceptions import InvalidColorChannelCount, MalformedHexadecimalColor

# %% colours


@dataclass(unsafe_hash=True, kw_only=True)
class Color:
    """
    A color stored as hue, saturation and value, with access to its red, green and blue
    channels and an independent opacity.

    Channel values are normalized from zero to one. The default color is opaque white.
    Equality and hashing compare the stored hue, saturation, value and opacity.
    """

    hue: float = 0.0
    """
    Position around the hue wheel, from zero inclusive to one exclusive.
    """

    saturation: float = 0.0
    """
    Color saturation from zero to one inclusive.
    """

    value: float = 1.0
    """
    Color value from zero to one inclusive.
    """

    opacity: float = 1.0
    """
    Opacity from zero to one inclusive.
    """

    def __eq__(self, other: object) -> bool:
        """
        A color equals every other color, of any subclass of :class:`Color`, with the
        same hue, saturation, value and opacity.
        """
        if not isinstance(other, Color):
            return NotImplemented
        return astuple(self) == astuple(other)

    def set_red_green_blue(self, *, red: float, green: float, blue: float) -> None:
        """
        Replace the color's red, green and blue channels while preserving opacity.
        """
        self.hue, self.saturation, self.value = rgb_to_hsv(
            float(red), float(green), float(blue)
        )

    @property
    def red(self) -> float:
        """
        Red channel of the color.
        """
        return self.to_red_green_blue()[0]

    @property
    def green(self) -> float:
        """
        Green channel of the color.
        """
        return self.to_red_green_blue()[1]

    @property
    def blue(self) -> float:
        """
        Blue channel of the color.
        """
        return self.to_red_green_blue()[2]

    def to_red_green_blue_opacity(self) -> tuple[float, float, float, float]:
        """
        Return the red, green and blue channels followed by the opacity.
        """
        return (*self.to_red_green_blue(), self.opacity)

    def to_red_green_blue(self) -> tuple[float, float, float]:
        """
        Return the red, green and blue channels converted from the stored hue,
        saturation and value.
        """
        return hsv_to_rgb(self.hue, self.saturation, self.value)

    @classproperty
    def opencv_maximum_channel_value(cls) -> int:
        """
        Largest channel value in an 8 bit OpenCV HSV_FULL image.
        """
        return np.iinfo(np.uint8).max

    @classproperty
    def opencv_hue_channel_count(cls) -> int:
        """
        Number of hue steps in one turn of an 8 bit OpenCV HSV_FULL image.
        """
        return cls.opencv_maximum_channel_value + 1

    @classmethod
    def from_opencv_hue_saturation_value_full(
        cls, *, hue: int, saturation: int, value: int
    ) -> Self:
        """
        Create a color from OpenCV's 8 bit HSV_FULL channels.
        """
        return cls(
            hue=hue / cls.opencv_hue_channel_count,
            saturation=saturation / cls.opencv_maximum_channel_value,
            value=value / cls.opencv_maximum_channel_value,
        )

    def to_opencv_hue_saturation_value_full(self) -> tuple[int, int, int]:
        """
        Return OpenCV's 8 bit HSV_FULL channels, excluding opacity.
        """
        return (
            int(self.hue * self.opencv_hue_channel_count),
            round(self.saturation * self.opencv_maximum_channel_value),
            round(self.value * self.opencv_maximum_channel_value),
        )

    def to_hexadecimal(self, *, prefix: str = "#") -> str:
        """
        Return two hexadecimal digits per red, green and blue channel, excluding
        opacity.
        """
        return prefix + "".join(
            f"{round(channel * 255):02X}" for channel in self.to_red_green_blue()
        )

    def to_red_green_blue_bytes(self) -> bytes:
        """
        :return: The red, green and blue channels as one byte each, the way an 8 bit
            image stores a pixel; the opacity is not part of it.
        """
        return bytes(round(channel * 255) for channel in self.to_red_green_blue())

    @classmethod
    def from_list(cls, *, color: Sequence[float]) -> Self:
        """
        Create a color from its red, green and blue channels, optionally followed by its
        opacity.
        """
        if len(color) not in (3, 4):
            raise InvalidColorChannelCount(channel_count=len(color))
        red, green, blue, *opacity = color
        if not opacity:
            return cls.from_red_green_blue(red=red, green=green, blue=blue)
        return cls.from_red_green_blue(
            red=red, green=green, blue=blue, opacity=opacity[0]
        )

    @classmethod
    def from_red_green_blue(
        cls,
        *,
        red: float = 1.0,
        green: float = 1.0,
        blue: float = 1.0,
        opacity: float = 1.0,
    ) -> Self:
        """
        Create a color from normalized red, green and blue channels and an independent
        opacity.
        """
        color = cls(opacity=float(opacity))
        color.set_red_green_blue(red=red, green=green, blue=blue)
        return color

    @classmethod
    def from_hexadecimal(
        cls,
        *,
        hexadecimal_color: str,
        prefix: str = "#",
        pattern: str = "(?:[0-9a-fA-F]{2}){3,4}",
    ) -> Self:
        """
        Read two hexadecimal digits for each of the red, green and blue channels and
        optionally the opacity, with an optional prefix.

        :raises MalformedHexadecimalColor: If the text is not hexadecimal color data.
        """
        digits = hexadecimal_color.removeprefix(prefix)
        if re.fullmatch(pattern, digits) is None:
            raise MalformedHexadecimalColor(hexadecimal_color=hexadecimal_color)
        return cls.from_list(
            color=[
                int(digits[index : index + 2], 16) / 255
                for index in range(0, len(digits), 2)
            ]
        )


# %% named colours


class NamedColor(Color, Enum):
    """
    Opaque colors with a common name, each given by its red, green and blue channels.

    .. note:: :attr:`Color.value` stays the value channel; ``_value_`` holds the member
        as a plain :class:`Color`.
    """

    PINK = 1.0, 0.0, 1.0
    BLACK = 0.0, 0.0, 0.0
    WHITE = 1.0, 1.0, 1.0
    RED = 1.0, 0.0, 0.0
    GREEN = 0.0, 1.0, 0.0
    BLUE = 0.0, 0.0, 1.0
    YELLOW = 1.0, 1.0, 0.0
    CYAN = 0.0, 1.0, 1.0
    MAGENTA = 1.0, 0.0, 1.0
    GREY = 0.5, 0.5, 0.5
    GRAY = 0.498, 0.498, 0.498
    BEIGE = 1.0, 0.827, 0.6078
    ORANGE = 1.0, 0.647, 0.0

    def __new__(cls, red: float, green: float, blue: float) -> Self:
        """
        Create the member, with the plain color of the given channels as its enum value.
        """
        member = object.__new__(cls)
        member._value_ = Color.from_red_green_blue(red=red, green=green, blue=blue)
        return member

    def __init__(self, red: float, green: float, blue: float) -> None:
        """
        Store the hue, saturation and value of the member's enum value.
        """
        super().__init__(
            hue=self._value_.hue,
            saturation=self._value_.saturation,
            value=self._value_.value,
        )
