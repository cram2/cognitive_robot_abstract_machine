"""
Tests for creating colours from their hue, saturation and value or from their red, green
and blue channels.
"""

from __future__ import annotations

# %% Imports
import pytest
import webcolors

from krrood.adapters.json_serializer import from_json, to_json
from krrood_image.color import (
    Color,
    NamedColor,
    StandardRedGreenBlueTransferFunction,
)


# %% Native color construction
@pytest.mark.parametrize("saturation, value", [(0.0, 0.5), (0.75, 0.0), (0.75, 0.5)])
def test_constructor_preserves_native_coordinates(
    saturation: float, value: float
) -> None:
    """
    Constructing a color retains native coordinates even for gray and black.
    """
    color = Color(hue=0.75, saturation=saturation, value=value, opacity=0.25)

    assert (color.hue, color.saturation, color.value, color.opacity) == (
        0.75,
        saturation,
        value,
        0.25,
    )


def test_red_green_blue_factory_accepts_explicit_channels() -> None:
    """
    Named red, green and blue channels are converted into native coordinates with
    independent opacity.
    """
    color = Color.from_red_green_blue(red=0.25, green=0.5, blue=0.75, opacity=0.5)

    assert (color.hue, color.saturation, color.value) == pytest.approx(
        (7 / 12, 2 / 3, 0.75)
    )
    assert color.to_red_green_blue_opacity() == (0.25, 0.5, 0.75, 0.5)


def test_default_color_is_opaque_white() -> None:
    """
    The generated dataclass constructor defaults to opaque white.
    """
    assert Color().to_red_green_blue_opacity() == (1.0, 1.0, 1.0, 1.0)


# %% Named colors
@pytest.mark.parametrize("named_color", list(NamedColor))
def test_a_named_color_is_the_css_color_of_its_name(named_color: NamedColor) -> None:
    """
    A named color is the opaque color CSS gives its name.
    """
    assert named_color.color.to_red_green_blue_bytes() == bytes(
        webcolors.name_to_rgb(named_color)
    )
    assert named_color.color.opacity == Color().opacity


def test_changing_a_named_colors_color_leaves_the_name_unchanged() -> None:
    """
    Each read of a named color makes a new color, so changing one changes no other.
    """
    changed = NamedColor.RED.color
    changed.opacity = 0.5
    assert NamedColor.RED.color.opacity == Color().opacity


def test_pink_and_magenta_are_different_colors() -> None:
    """
    Pink is the light red of CSS, not magenta.
    """
    assert NamedColor.PINK.color != NamedColor.MAGENTA.color


@pytest.mark.parametrize("named_color", list(NamedColor))
def test_a_named_color_survives_json(named_color: NamedColor) -> None:
    """
    A named color read back from JSON is the same member.
    """
    assert from_json(to_json(named_color)) is named_color


# %% Linear light
@pytest.mark.parametrize(
    "linear, encoded",
    [
        (0.0, 0.0),
        (
            StandardRedGreenBlueTransferFunction.STRAIGHT_SEGMENT_END,
            StandardRedGreenBlueTransferFunction.STRAIGHT_SEGMENT_END
            * StandardRedGreenBlueTransferFunction.STRAIGHT_SEGMENT_SLOPE,
        ),
        (0.2, 0.4845292),
        (1.0, 1.0),
    ],
)
def test_linear_factory_encodes_each_channel_as_standard_red_green_blue(
    linear: float, encoded: float
) -> None:
    """
    Linear light becomes the sRGB channel the standard's transfer function gives it.
    """
    color = Color.from_linear_red_green_blue(red=linear, green=linear, blue=linear)

    assert color.to_red_green_blue() == pytest.approx((encoded, encoded, encoded))


def test_linear_factory_keeps_the_opacity() -> None:
    """
    The opacity is not light, so it is kept as given instead of encoded.
    """
    color = Color.from_linear_red_green_blue(red=0.2, green=0.5, blue=0.9, opacity=0.3)

    assert color.opacity == 0.3


@pytest.mark.parametrize("red, green, blue", [(0.2, 0.5, 0.9), (0.001, 0.002, 0.003)])
def test_linear_channels_survive_encoding_and_decoding(
    red: float, green: float, blue: float
) -> None:
    """
    Decoding a color made from linear light gives that light back, on the straight line
    of the standard for dark channels as well as on its curve.
    """
    color = Color.from_linear_red_green_blue(red=red, green=green, blue=blue)

    assert color.to_linear_red_green_blue() == pytest.approx((red, green, blue))


def test_linear_factory_limits_channels_to_the_range_a_color_holds() -> None:
    """
    Light beyond full brightness shows at full brightness, and none below no light.
    """
    color = Color.from_linear_red_green_blue(red=2.0, green=-0.5, blue=1.0)

    assert color.to_red_green_blue() == pytest.approx((1.0, 0.0, 1.0))
