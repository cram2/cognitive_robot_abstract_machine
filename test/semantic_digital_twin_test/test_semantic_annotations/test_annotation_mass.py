"""
The mass of an annotation is the mass of the bodies it references, its parts included.
"""

import numpy as np
import pytest

from semantic_digital_twin.adapters.mesh import STLParser
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.qualities.exceptions import (
    ConflictingMassDensities,
)
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bread,
    Door,
    Handle,
    Milk,
    Spoon,
)
from semantic_digital_twin.world_description.contact import ContactParameters
from semantic_digital_twin.world_description.exceptions import ShapesEncloseNoVolume
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.inertial_properties import Inertial
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

BODY_SCALE = Scale(x=0.1, y=0.1, z=0.1)
"""
Extents of the door's body.
"""

HANDLE_SCALE = Scale(x=0.05, y=0.1, z=0.1)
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
    body = Body(name=PrefixedName(name=name, prefix="annotation_mass"))
    body.collision = ShapeCollection(
        shapes=[
            Box(
                origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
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
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        world.add_connection(connection=FixedConnection(parent=body, child=handle_body))
        world.add_semantic_annotation(semantic_annotation=door)
        world.add_semantic_annotation(semantic_annotation=handle)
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


def test_the_mass_of_filled_shapes_is_that_of_their_inertial():
    body = _box_body("carton", BODY_SCALE)
    milk = Milk(root=body)

    assert milk.mass_when_filling(shapes=body.collision) == pytest.approx(
        milk.inertial_when_filling(shapes=body.collision).mass
    )


def test_shapes_enclosing_no_volume_have_no_inertia():
    body = _box_body("sheet", Scale(x=0.1, y=0.1, z=0.0))

    with pytest.raises(ShapesEncloseNoVolume):
        Inertial.from_uniform_density(density=1000.0, shapes=body.collision)


def test_shapes_filled_with_a_material_of_unknown_density_have_no_inertial():
    body = _box_body("carton", BODY_SCALE)

    assert (
        Milk(root=body, mass_density=None).inertial_when_filling(shapes=body.collision)
        is None
    )


def _annotated_in_world(body: Body, *annotations) -> None:
    """
    Add ``body`` and ``annotations`` to a world of their own.
    """
    world = World()
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        for annotation in annotations:
            world.add_semantic_annotation(semantic_annotation=annotation)


def test_an_annotation_weighs_its_body_without_an_inertial_by_its_material():
    body = _box_body("carton", BODY_SCALE)
    milk = Milk(root=body)
    _annotated_in_world(body, milk)

    assert milk.mass == pytest.approx(
        milk.mass_density.value.center() * body.collision[0].volume
    )


def test_a_body_whose_annotations_state_different_densities_is_refused():
    """
    Milk and bread rooted at one body state different densities, so its material is
    unknown.
    """
    body = _box_body("loaf", BODY_SCALE)
    _annotated_in_world(body, Milk(root=body), Bread(root=body))

    with pytest.raises(ConflictingMassDensities):
        HasRootBody.material_inertial(body=body)


def test_a_body_whose_shapes_enclose_no_volume_is_not_filled_with_its_material():
    """
    The spoon's mesh is open, so it has no volume to fill with the spoon's material.
    """
    world = STLParser(
        file_path="package://iai_objects/objects/spoon.stl"
    ).create_world()
    with world.modify_world():
        world.add_semantic_annotation(semantic_annotation=Spoon(root=world.root))

    assert HasRootBody.material_inertial(body=world.root) is None


# %% the friction of a body's surface


def test_a_bodys_sliding_friction_is_what_its_contact_parameters_declare():
    body = _box_body("cup", BODY_SCALE)
    ContactParameters.create_for_grasped_object(sliding_friction=0.1).apply_to(
        bodies=[body]
    )

    assert body.sliding_friction == pytest.approx(0.1)


def test_a_body_without_contact_parameters_has_no_sliding_friction():
    assert _box_body("cup", BODY_SCALE).sliding_friction is None
