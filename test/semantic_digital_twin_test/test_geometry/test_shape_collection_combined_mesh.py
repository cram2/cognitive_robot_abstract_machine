"""
The combined mesh of a shape collection whose shapes change.
"""

from __future__ import annotations

import numpy as np
import pytest

from krrood_image.color import Color
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world_description.geometry import (
    Box,
    Cylinder,
    Scale,
    Shape,
    Sphere,
)
from semantic_digital_twin.world_description.shape_collection import ShapeCollection


# %% the combined mesh covers the shapes the collection holds now


def test_combined_mesh_covers_a_shape_appended_after_it_was_read() -> None:
    unit_box = Box(scale=Scale(x=1.0, y=1.0, z=1.0))
    shapes = ShapeCollection(shapes=[unit_box])
    shapes.combined_mesh

    shifted_box = Box(
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=2.0),
        scale=Scale(x=1.0, y=1.0, z=1.0),
    )
    shapes.append(shape=shifted_box)

    assert shapes.combined_mesh.bounds[1][0] == shifted_box.origin.to_np()[0, 3] + (
        shifted_box.scale.x / 2
    )


def test_combined_mesh_leaves_out_a_shape_removed_after_it_was_read() -> None:
    kept_box = Box(scale=Scale(x=1.0, y=1.0, z=1.0))
    removed_box = Box(scale=Scale(x=3.0, y=3.0, z=3.0))
    shapes = ShapeCollection(shapes=[kept_box, removed_box])
    shapes.combined_mesh

    shapes.shapes.remove(removed_box)

    assert shapes.combined_mesh.extents.tolist() == kept_box.scale.to_np().tolist()


def test_combined_mesh_follows_a_shape_whose_origin_was_replaced() -> None:
    box = Box(scale=Scale(x=1.0, y=1.0, z=1.0))
    shapes = ShapeCollection(shapes=[box])
    shapes.combined_mesh

    box.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=2.0)

    assert np.allclose(shapes.combined_mesh.bounds.mean(axis=0), [2.0, 0.0, 0.0])


def test_combined_mesh_follows_a_shape_whose_origin_was_changed_in_place() -> None:
    box = Box(scale=Scale(x=1.0, y=1.0, z=1.0))
    shapes = ShapeCollection(shapes=[box])
    shapes.combined_mesh

    box.origin[0, 3] = 2.0

    assert np.allclose(shapes.combined_mesh.bounds.mean(axis=0), [2.0, 0.0, 0.0])


def test_combined_mesh_follows_a_box_scaled_in_place() -> None:
    box = Box(scale=Scale(x=1.0, y=1.0, z=1.0))
    shapes = ShapeCollection(shapes=[box])
    shapes.combined_mesh

    box.scale.x = 4.0

    assert shapes.combined_mesh.extents.tolist() == box.scale.to_np().tolist()


@pytest.mark.parametrize("shape_type", [Box, Cylinder, Sphere])
def test_combined_mesh_takes_the_colour_its_shapes_are_dyed_in(
    shape_type: type[Shape],
) -> None:
    shape = shape_type()
    shapes = ShapeCollection(shapes=[shape])
    shapes.combined_mesh

    shapes.dye_shapes(color=Color.from_red_green_blue(red=1.0, green=0.0, blue=0.0))

    assert np.array_equal(
        shapes.combined_mesh.visual.vertex_colors, shape.mesh.visual.vertex_colors
    )


# %% the combined mesh is reused while the shapes stay as they are


def test_combined_mesh_of_unchanged_shapes_is_the_same_object() -> None:
    shapes = ShapeCollection(shapes=[Box(), Sphere()])

    assert shapes.combined_mesh is shapes.combined_mesh
