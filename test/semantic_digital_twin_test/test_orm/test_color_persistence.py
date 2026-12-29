"""
Tests for storing a shape's colour in a database and reading it back unchanged.
"""

from __future__ import annotations

# %% Imports

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from krrood.ormatic.data_access_objects.helper import to_data_access_object
from krrood_image.color import Color, NamedColor
from semantic_digital_twin.world_description.geometry import Box, Scale

# %% Color persistence


@pytest.mark.parametrize("constructed_from_hue_saturation_value", [False, True])
def test_color_retains_hue_saturation_value_after_database_roundtrip(
    in_memory_session_maker: sessionmaker[Session],
    constructed_from_hue_saturation_value: bool,
) -> None:
    """
    Database persistence retains stored hue, saturation, value, and opacity.
    """
    color = (
        Color(hue=0.75, saturation=0.0, value=0.5, opacity=0.25)
        if constructed_from_hue_saturation_value
        else Color.from_red_green_blue(red=0.25, green=0.5, blue=0.75, opacity=0.25)
    )
    stored_color = to_data_access_object(source_object=color)
    with in_memory_session_maker() as session:
        session.add(stored_color)
        session.commit()
        session.expunge_all()
        restored = session.scalar(select(type(stored_color))).from_data_access_object()

    assert restored.hue == color.hue
    assert restored.saturation == color.saturation
    assert restored.value == color.value
    assert restored.opacity == color.opacity


def test_a_shape_with_a_named_color_is_read_back_with_an_equal_color(
    in_memory_session_maker: sessionmaker[Session],
) -> None:
    """
    A shape colored by a named color is stored with that color's channels and read back
    with an equal color.
    """
    stored_box = to_data_access_object(
        source_object=Box(
            scale=Scale(x=1.0, y=1.0, z=1.0), color=NamedColor.BEIGE.color
        )
    )
    with in_memory_session_maker() as session:
        session.add(stored_box)
        session.commit()
        session.expunge_all()
        restored = session.scalar(select(type(stored_box))).from_data_access_object()

    assert restored.color == NamedColor.BEIGE.color
