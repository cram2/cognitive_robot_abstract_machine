"""
Tests for creating colours from their hue, saturation and value or from their red, green
and blue channels.
"""

from __future__ import annotations

# %% Imports
import pytest
import webcolors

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
