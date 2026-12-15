"""
Colours, stored as hue, saturation and value with an independent opacity.
"""

from __future__ import annotations

import re
from colorsys import hsv_to_rgb, rgb_to_hsv
from dataclasses import dataclass
from enum import Enum, StrEnum

import numpy as np
import webcolors
from typing_extensions import Self, Sequence

from krrood.patterns.classproperty import classproperty
from krrood_image.exceptions import MalformedHexadecimalColor

# %% transfer function


class StandardRedGreenBlueTransferFunction(float, Enum):
    """
    The transfer function of IEC 61966-2-1, the sRGB standard, between linear light and
    the encoded channels a screen shows: a straight line for dark values, a power curve
    above it.
    """

    STRAIGHT_SEGMENT_END = 0.0031308
    """
    The largest linear value encoded along the straight line instead of the curve.
    """

    STRAIGHT_SEGMENT_SLOPE = 12.92
    """
    The slope of the straight line: a linear value up to :attr:`STRAIGHT_SEGMENT_END` is
    encoded as this factor times itself.
    """

    CURVE_EXPONENT = 2.4
    """
    The exponent of the curve: a linear value above :attr:`STRAIGHT_SEGMENT_END` is
    encoded through its power of one over this exponent.
    """

    CURVE_OFFSET = 0.055
    """
    The offset of the curve, with which it meets the straight line at
    :attr:`STRAIGHT_SEGMENT_END`.
    """

    @classmethod
    def encode(cls, *, linear: float) -> float:
        """
        :param linear: A channel of linear light.
        :return: The channel encoded as sRGB.
        """
        if linear <= cls.STRAIGHT_SEGMENT_END:
            return cls.STRAIGHT_SEGMENT_SLOPE * linear
        return (1 + cls.CURVE_OFFSET) * float(
            np.power(linear, 1 / cls.CURVE_EXPONENT)
        ) - cls.CURVE_OFFSET

    @classmethod
    def decode(cls, *, encoded: float) -> float:
        """
        :param encoded: A channel encoded as sRGB.
        :return: The channel as linear light.
        """
        if encoded <= cls.STRAIGHT_SEGMENT_END * cls.STRAIGHT_SEGMENT_SLOPE:
            return encoded / cls.STRAIGHT_SEGMENT_SLOPE
        return float(
            np.power(
                (encoded + cls.CURVE_OFFSET) / (1 + cls.CURVE_OFFSET),
                cls.CURVE_EXPONENT,
            )
        )


# %% colours


@dataclass(unsafe_hash=True, kw_only=True)
class Color:
    """
    A color stored as hue, saturation and value, with access to its sRGB-encoded red,
    green and blue channels, as a screen shows them, and an independent opacity.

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
    def from_linear_red_green_blue(
        cls,
        *,
        red: float = 1.0,
        green: float = 1.0,
        blue: float = 1.0,
        opacity: float = 1.0,
    ) -> Self:
        """
        Create a color from red, green and blue light stated linearly, as renderers and
        scene files state it, and an independent opacity, encoding each channel with
        :class:`StandardRedGreenBlueTransferFunction`.

        Encoded channels outside zero to one are limited to it.
        """
        red, green, blue = (
            float(
                np.clip(
                    StandardRedGreenBlueTransferFunction.encode(linear=channel),
                    0.0,
                    1.0,
                )
            )
            for channel in (red, green, blue)
        )
        return cls.from_red_green_blue(red=red, green=green, blue=blue, opacity=opacity)

    def to_linear_red_green_blue(self) -> tuple[float, float, float]:
        """
        Return the red, green and blue channels decoded to linear light with
        :class:`StandardRedGreenBlueTransferFunction`.
        """
        red, green, blue = (
            StandardRedGreenBlueTransferFunction.decode(encoded=channel)
            for channel in self.to_red_green_blue()
        )
        return red, green, blue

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
        red, green, blue, *opacity = (
            int(digits[index : index + 2], 16) / 255
            for index in range(0, len(digits), 2)
        )
        if not opacity:
            return cls.from_red_green_blue(red=red, green=green, blue=blue)
        return cls.from_red_green_blue(
            red=red, green=green, blue=blue, opacity=opacity[0]
        )


# %% named colours


class NamedColor(StrEnum):
    """
    Opaque colors named by their CSS color keyword.
    """

    PINK = "pink"
    BLACK = "black"
    WHITE = "white"
    RED = "red"
    GREEN = "green"
    LIME = "lime"
    BLUE = "blue"
    YELLOW = "yellow"
    CYAN = "cyan"
    MAGENTA = "magenta"
    GRAY = "gray"
    BEIGE = "beige"
    ORANGE = "orange"

    @property
    def color(self) -> Color:
        """
        A new opaque color with the red, green and blue channels CSS gives this name.
        """
        return Color.from_hexadecimal(hexadecimal_color=webcolors.name_to_hex(self))
