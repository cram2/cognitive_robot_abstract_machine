"""
Blur measurement accepts images through its keyword-only interface.
"""

from __future__ import annotations

# %% Imports
import numpy as np
import pytest

from robokudo.annotators.blur import BlurAnnotator


# %% Blur measurement
def test_uniform_image_has_zero_blur_metric() -> None:
    """
    A constant color image has no Laplacian variance.
    """
    image = np.full((8, 8, 3), 127, dtype=np.uint8)
    assert BlurAnnotator().compute_bluriness(img=image) == 0.0


def test_blur_measurement_rejects_positional_image() -> None:
    """
    Passing an image positionally violates the annotator's public contract.
    """
    image = np.full((8, 8, 3), 127, dtype=np.uint8)
    with pytest.raises(TypeError):
        BlurAnnotator().compute_bluriness(image)
