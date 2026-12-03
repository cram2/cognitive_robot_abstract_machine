"""
Tests for creating colours from their hue, saturation and value or from their red, green
and blue channels.
"""

from __future__ import annotations

# %% Imports
import pytest

from krrood.adapters.json_serializer import from_json, to_json
from krrood_image.color import Color, NamedColor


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
def test_a_named_color_equals_the_color_of_its_channels(
    named_color: NamedColor,
) -> None:
    """
    A named color is the opaque color its red, green and blue channels make.
    """
    assert named_color == named_color._value_
    assert hash(named_color) == hash(named_color._value_)
    assert named_color.opacity == Color().opacity


def test_a_named_color_keeps_its_value_channel() -> None:
    """
    A named color's :attr:`Color.value` is its value channel, not the enum's value.
    """
    assert NamedColor.GREY.value == 0.5


@pytest.mark.parametrize("named_color", list(NamedColor))
def test_a_named_color_survives_json(named_color: NamedColor) -> None:
    """
    A named color read back from JSON is the same member.
    """
    assert from_json(to_json(named_color)) is named_color
