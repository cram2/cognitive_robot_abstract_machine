"""
The mass of an annotation is the mass of the bodies it references, its parts included.
"""

import numpy as np
import pytest

from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Door,
    Handle,
    Milk,
)
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.inertial_properties import Inertial
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

BODY_SCALE = Scale(0.1, 0.1, 0.1)
"""
Extents of the door's body.
"""

HANDLE_SCALE = Scale(0.05, 0.1, 0.1)
"""
Extents of the door's handle, half the body's volume.
"""

HANDLE_OFFSET = 0.075
"""
How far along x the handle's center is from the body's.
"""


def _box_body(name: str, scale: Scale, x: float = 0.0) -> Body:
    """
    :return: A body colliding as a box of ``scale`` centered ``x`` along its x-axis.
    """
    body = Body(name=PrefixedName(name, prefix="annotation_mass"))
    body.collision = ShapeCollection(
        [
            Box(
                origin=HomogeneousTransformationMatrix.from_xyz_rpy(
                    x=x, reference_frame=body
                ),
                scale=scale,
            )
        ],
        reference_frame=body,
    )
    return body


@pytest.fixture
def door() -> Door:
    """
    A door whose box-shaped body has a box-shaped handle as a body of its own.
    """
    body = _box_body("door", BODY_SCALE)
    handle_body = _box_body("handle", HANDLE_SCALE, x=HANDLE_OFFSET)
    door = Door(root=body)
    handle = Handle(root=handle_body)
    world = World()
    with world.modify_world():
        world.add_kinematic_structure_entity(body)
        world.add_connection(FixedConnection(parent=body, child=handle_body))
        world.add_semantic_annotation(door)
        world.add_semantic_annotation(handle)
        door.add(part=handle)
    return door


def test_the_mass_of_an_annotation_includes_its_parts(door):
    door.root.inertial = Inertial(mass=0.3)
    door.handle.root.inertial = Inertial(mass=0.1)

    assert door.mass == pytest.approx(0.4)
    assert door.handle.mass == pytest.approx(0.1)


# %% a body filled uniformly with a material


def test_a_box_of_uniform_density_weighs_its_volume_times_the_density():
    """
    A box off the body's origin weighs its volume times the density, with its center of
    mass at the box's center and the inertia of a solid box about it.
    """
    body = _box_body("filled", HANDLE_SCALE, x=HANDLE_OFFSET)
    density = 1000.0
    x, y, z = HANDLE_SCALE.x, HANDLE_SCALE.y, HANDLE_SCALE.z
    mass = density * x * y * z

    inertial = Inertial.from_uniform_density(density=density, shapes=body.collision)

    assert (
        inertial.mass,
        inertial.center_of_mass.to_np()[:3].tolist(),
        np.diag(inertial.inertia.data).tolist(),
    ) == (
        pytest.approx(mass),
        pytest.approx([HANDLE_OFFSET, 0.0, 0.0]),
        pytest.approx(
            [
                mass * (y * y + z * z) / 12,
                mass * (x * x + z * z) / 12,
                mass * (x * x + y * y) / 12,
            ]
        ),
    )


def test_shapes_filled_with_an_annotations_material_weigh_its_density_times_their_volume():
    body = _box_body("carton", BODY_SCALE)
    milk = Milk(root=body)

    inertial = milk.inertial_when_filling(shapes=body.collision)

    assert inertial.mass == pytest.approx(
        milk.mass_density.value.center() * body.collision[0].volume
    )


def test_shapes_filled_with_a_material_of_unknown_density_have_no_inertial():
    body = _box_body("carton", BODY_SCALE)

    assert (
        Milk(root=body, mass_density=None).inertial_when_filling(shapes=body.collision)
        is None
    )
