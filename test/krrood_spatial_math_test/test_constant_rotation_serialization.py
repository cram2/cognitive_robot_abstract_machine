"""
Tests that a constant rotation becomes a quaternion numerically, with the values of the
symbolic conversion.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

import krrood_spatial_math.spatial_types as spatial_types
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Quaternion,
    RotationMatrix,
)

# %% a constant transform is serialized from its numbers


def test_serializing_a_constant_transform_builds_no_symbolic_quaternion(
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Once one transform was serialized, no further one builds the symbolic conversion.
    """
    transform = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1.0, y=2.0, z=3.0, roll=0.1, pitch=0.2, yaw=0.3
    )
    transform.to_json()
    symbolic_conversions = []
    convert = spatial_types.rotation_matrix_to_quaternion
    monkeypatch.setattr(
        spatial_types,
        "rotation_matrix_to_quaternion",
        lambda matrix: symbolic_conversions.append(matrix) or convert(matrix),
    )

    transform.to_json()

    assert symbolic_conversions == []


# %% the numeric conversion agrees with the symbolic one


NEARLY_NOTHING = 1e-9
"""
An angle that puts a rotation just beside the turns the conversion branches at.
"""


@pytest.mark.parametrize(
    "roll, pitch, yaw",
    [
        tuple(quarter * np.pi / 2 + offset for quarter in quarters)
        for quarters in product(range(-1, 3), repeat=3)
        for offset in (0.0, NEARLY_NOTHING, -NEARLY_NOTHING, 0.3)
    ],
)
def test_a_constant_rotation_has_the_quaternion_of_the_symbolic_conversion(
    roll: float, pitch: float, yaw: float
):
    """
    Both give the same quaternion, its sign included, also beside the quarter and half
    turns where the conversion takes another branch.
    """
    rotation = RotationMatrix.from_rpy(roll=roll, pitch=pitch, yaw=yaw)
    symbolic = spatial_types.rotation_matrix_to_quaternion(rotation.generic_matrix)

    quaternion = Quaternion.from_rotation_matrix(rotation_matrix=rotation)

    np.testing.assert_allclose(quaternion.to_np(), symbolic.to_np(), atol=1e-15)
