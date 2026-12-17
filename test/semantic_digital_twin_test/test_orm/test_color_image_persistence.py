"""
Tests for storing a colour image in a database and reading it back unchanged.
"""

from __future__ import annotations

# %% Imports

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from krrood.ormatic.data_access_objects.helper import to_data_access_object
from krrood_image.color import NamedColor
from krrood_image.coordinates import ImageBox, ImageResolution
from krrood_image.image import ColorImage

# %% Color image persistence


def test_color_image_keeps_its_pixels_after_database_roundtrip(
    in_memory_session_maker: sessionmaker[Session],
) -> None:
    """
    An image read back from the database has the same bytes, shape and byte type.
    """
    image = ColorImage.uniform(
        resolution=ImageResolution(width=7, height=5), color=NamedColor.BLACK.color
    ).framed(
        around=ImageBox.from_corner_and_size(left=1, top=1, width=4, height=3),
        color=NamedColor.ORANGE.color,
    )
    stored_image = to_data_access_object(source_object=image)
    with in_memory_session_maker() as session:
        session.add(stored_image)
        session.commit()
        session.expunge_all()
        restored = session.scalar(select(type(stored_image))).from_data_access_object()

    assert restored.pixels.dtype == image.pixels.dtype
    np.testing.assert_array_equal(restored.pixels, image.pixels)
