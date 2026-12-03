"""
Tests for colours stored as hue, saturation and value: reading their red, green and blue
channels, equality, hashing and JSON.
"""

from __future__ import annotations

# %% Imports
from copy import copy

import pytest

from krrood.adapters.json_serializer import from_json, to_json
from krrood_image.color import Color, NamedColor
from krrood_image.exceptions import InvalidColorChannelCount


# %% Stored hue, saturation, and value
@pytest.mark.parametrize("saturation, value", [(0.0, 0.5), (0.75, 0.0), (0.75, 0.5)])
def test_reading_red_green_blue_preserves_stored_hue_saturation_value(
    saturation: float, value: float
) -> None:
    """
    Access to the red, green and blue channels leaves stored hue, saturation, and value
    unchanged.
    """
    expected_color = Color(hue=0.75, saturation=saturation, value=value, opacity=0.5)
    color = copy(expected_color)

    color.to_red_green_blue()
    color.to_red_green_blue_opacity()
    color.to_hexadecimal()

    assert color.hue == expected_color.hue
    assert color.saturation == expected_color.saturation
    assert color.value == expected_color.value
    assert color.opacity == expected_color.opacity


def test_red_green_blue_factory_exposes_red_green_blue_channels() -> None:
    """
    The red, green and blue accessors expose the channels supplied to the red, green and
    blue factory.
    """
    color = Color.from_red_green_blue(red=0.25, green=0.5, blue=0.75, opacity=0.5)

    assert (
        color.red,
        color.green,
        color.blue,
        color.opacity,
    ) == color.to_red_green_blue_opacity()


def test_red_green_blue_converts_to_normalized_hue_saturation_value() -> None:
    """
    Colors created from red, green and blue expose normalized hue, saturation, and
    value.
    """
    color = NamedColor.GREEN

    assert color.hue == 1 / 3
    assert color.saturation == 1.0
    assert color.value == 1.0


def test_hue_saturation_value_exposes_red_green_blue_channels() -> None:
    """
    A color made from hue, saturation and value exposes its converted red, green and
    blue channels through the existing API.
    """
    color = Color(hue=0.75, saturation=0.5, value=0.5, opacity=0.25)

    assert color.to_red_green_blue_opacity() == (0.375, 0.25, 0.5, 0.25)
    assert (
        color.red,
        color.green,
        color.blue,
        color.opacity,
    ) == color.to_red_green_blue_opacity()


def test_invalid_channel_count_raises_color_exception() -> None:
    """
    A color requires red, green and blue channels and optional opacity.
    """
    with pytest.raises(InvalidColorChannelCount):
        Color.from_list(color=[])


# %% Color identity


def test_red_green_blue_and_hue_saturation_value_construction_share_equality_and_hash() -> (
    None
):
    """
    Equivalent colors constructed from either channel format share a dictionary key.
    """
    red_green_blue_color = NamedColor.RED
    hue_saturation_value_color = Color(hue=0.0, saturation=1.0, value=1.0)

    assert hue_saturation_value_color == red_green_blue_color
    assert hash(hue_saturation_value_color) == hash(red_green_blue_color)
    assert len({hue_saturation_value_color, red_green_blue_color}) == 1


@pytest.mark.parametrize(
    "first, second",
    [
        (
            Color(hue=0.25, saturation=0.0, value=0.5),
            Color(hue=0.75, saturation=0.0, value=0.5),
        ),
        (
            Color(hue=0.25, saturation=0.25, value=0.0),
            Color(hue=0.25, saturation=0.75, value=0.0),
        ),
    ],
)
def test_visually_identical_colors_preserve_distinct_coordinates(
    first: Color, second: Color
) -> None:
    """
    Distinct hue, saturation and value coordinates remain separate dictionary keys even
    for identical red, green and blue channels.
    """
    assert first.to_red_green_blue_opacity() == second.to_red_green_blue_opacity()
    assert first != second
    assert len({first, second}) == 2


def test_color_hash_uses_stored_coordinates() -> None:
    """
    The color hash is determined by its stored hue, saturation, value and opacity.
    """
    color = Color(hue=0.25, saturation=0.0, value=0.5, opacity=0.75)

    assert hash(color) == hash(
        (color.hue, color.saturation, color.value, color.opacity)
    )


# %% Color serialization
@pytest.mark.parametrize("saturation, value", [(0.0, 0.5), (0.75, 0.0)])
def test_serialization_preserves_stored_hue_saturation_value(
    saturation: float, value: float
) -> None:
    """
    JSON persistence preserves stored hue, saturation, value, and opacity.
    """
    color = Color(hue=0.75, saturation=saturation, value=value, opacity=0.5)

    restored = from_json(to_json(color))

    assert restored.hue == color.hue
    assert restored.saturation == color.saturation
    assert restored.value == color.value
    assert restored.opacity == color.opacity


def test_serialization_preserves_red_green_blue_created_color() -> None:
    """
    Red, green and blue created colors retain their stored hue, saturation and value and
    opacity.
    """
    color = Color.from_red_green_blue(red=0.25, green=0.5, blue=0.75, opacity=0.5)

    restored = from_json(to_json(color))

    assert restored.hue == color.hue
    assert restored.saturation == color.saturation
    assert restored.value == color.value
    assert restored.opacity == color.opacity
