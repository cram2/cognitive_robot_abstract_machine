"""
Fixtures for the colour image tests: the size of the images drawn on, a black image of
that size and the colour pasted onto it.
"""

from __future__ import annotations

import pytest

from krrood_image.color import Color, NamedColor
from krrood_image.coordinates import ImageResolution
from krrood_image.image import ColorImage

# %% images to draw on


@pytest.fixture
def resolution() -> ImageResolution:
    """
    The size of the images drawn on, wider than it is tall.
    """
    return ImageResolution(width=200, height=100)


@pytest.fixture
def black_image(resolution: ImageResolution) -> ColorImage:
    """
    An image of that size, every pixel black.
    """
    return ColorImage.uniform(resolution=resolution, color=NamedColor.BLACK.color)


@pytest.fixture
def picture_color() -> Color:
    """
    The one colour of the pictures pasted onto the black image.
    """
    return Color.from_hexadecimal(hexadecimal_color="#C8C8C8")
