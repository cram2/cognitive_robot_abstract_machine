import numpy as np
import pytest
from krrood.random_events.interval import closed

from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.datastructures.variables import SpatialVariables
from semantic_digital_twin.robots.hsrb import HSRB
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.shape_collection import (
    BoundingBoxCollection,
)
from semantic_digital_twin.world_description.world_entity import Body
from krrood.random_events.product_algebra import Event, SimpleEvent


def test_volumetric_bounding_box_transform_same_frame(pr2_apartment_state_reset):
    bb = VolumetricBoundingBox(
        min_x=-1,
        min_y=-1,
        min_z=-1,
        max_x=1,
        max_y=1,
        max_z=1,
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            reference_frame=pr2_apartment_state_reset.root
        ),
    )

    new_origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0, y=0, z=1, reference_frame=pr2_apartment_state_reset.root
    )

    assert bb.min_x == -1
    assert bb.max_x == 1
    assert bb.min_y == -1
    assert bb.max_y == 1
    assert bb.min_z == -1
    assert bb.max_z == 1
    assert bb.origin.position.to_np().tolist() == [0, 0, 0, 1]

    new_origin_bb = bb.transform_to_origin(reference_T_new_origin=new_origin)

    assert new_origin_bb.min_x == -1
    assert new_origin_bb.max_x == 1
    assert new_origin_bb.min_y == -1
    assert new_origin_bb.max_y == 1
    assert new_origin_bb.min_z == -2
    assert new_origin_bb.max_z == 0
    assert new_origin_bb.origin.position.to_np().tolist() == [0, 0, 1, 1]


def test_volumetric_bounding_box_transform_different_frame(pr2_apartment_state_reset):
    bb = VolumetricBoundingBox(
        min_x=0,
        min_y=0,
        min_z=0,
        max_x=1,
        max_y=1,
        max_z=1,
        origin=pr2_apartment_state_reset.root.global_pose,
    )

    new_origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0,
        y=0,
        z=0,
        reference_frame=pr2_apartment_state_reset.get_body_by_name(
            name="base_footprint"
        ),
    )

    assert bb.min_x == 0
    assert bb.max_x == 1
    assert bb.min_y == 0
    assert bb.max_y == 1
    assert bb.min_z == 0
    assert bb.max_z == 1
    assert bb.origin.position.to_np().tolist() == [0, 0, 0, 1]

    new_origin_bb = bb.transform_to_origin(reference_T_new_origin=new_origin)

    assert new_origin_bb.min_x == -1.3
    assert new_origin_bb.max_x == pytest.approx(-0.3, abs=0.001)
    assert new_origin_bb.min_y == -2
    assert new_origin_bb.max_y == -1
    assert new_origin_bb.min_z == 0
    assert new_origin_bb.max_z == 1
    assert new_origin_bb.origin.position.to_np().tolist() == [0, 0, 0, 1]


def test_volumetric_bounding_box_transform_rotated():
    world = World()
    with world.modify_world():
        body1 = Body(name=PrefixedName(name="body1"))
        body2 = Body(name=PrefixedName(name="body2"))

        connection = FixedConnection(
            parent=body1,
            child=body2,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1, y=0, z=0, yaw=np.pi / 2
            ),
        )

        world.add_connection(connection=connection)

    bb = VolumetricBoundingBox(
        min_x=-0.5,
        min_y=-1,
        min_z=0,
        max_x=0.5,
        max_y=1,
        max_z=1,
        origin=body2.global_pose,
    )

    new_origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        reference_frame=body1
    )

    new_bb = bb.transform_to_origin(reference_T_new_origin=new_origin)

    assert new_bb.min_x == 0.0
    assert new_bb.max_x == 2.0
    assert new_bb.min_y == pytest.approx(-0.5, abs=0.001)
    assert new_bb.max_y == pytest.approx(0.5, abs=0.001)
    assert new_bb.min_z == 0
    assert new_bb.max_z == 1

    assert sum(bb.dimensions) == sum(new_bb.dimensions)


def test_event_casting(pr2_apartment_state_reset):
    simple_event = SimpleEvent.from_data(
        {
            SpatialVariables.x.value: closed(0, 2),
            SpatialVariables.y.value: closed(0, 2),
            SpatialVariables.z.value: closed(0, 2),
        }
    )
    event = Event.from_simple_sets(simple_event)

    bbc = BoundingBoxCollection.from_event(
        box_type=VolumetricBoundingBox,
        reference_frame=pr2_apartment_state_reset.root,
        event=event,
    )
    bb = bbc.bounding_boxes[0]
    assert len(bbc.bounding_boxes) == 1
    assert bb.x_interval.lower == 0
    assert bb.x_interval.upper == 2

    assert bb.y_interval.lower == 0
    assert bb.y_interval.upper == 2
    assert bb.z_interval.lower == 0
    assert bb.z_interval.upper == 2

    assert bb.min_x == -1
    assert bb.max_x == 1


def test_volume():
    bb = VolumetricBoundingBox(
        min_x=-0.5,
        min_y=-1,
        min_z=0,
        max_x=0.5,
        max_y=1,
        max_z=3,
        origin=HomogeneousTransformationMatrix3Dimensional(),
    )

    assert bb.volume == 6.0


def test_volume_of_a_flat_bounding_box_vanishes():
    bb = VolumetricBoundingBox(
        min_x=-0.5,
        min_y=-1,
        min_z=1,
        max_x=0.5,
        max_y=1,
        max_z=1,
        origin=HomogeneousTransformationMatrix3Dimensional(),
    )

    assert bb.volume == 0.0


def test_contains(pr2_apartment_state_reset):
    bb = VolumetricBoundingBox(
        min_x=-0.5,
        min_y=-1,
        min_z=0,
        max_x=0.5,
        max_y=1,
        max_z=1,
        origin=pr2_apartment_state_reset.root.global_pose,
    )

    point = Point3Dimensional(0, 0, 0, reference_frame=pr2_apartment_state_reset.root)

    assert bb.contains(point=point)
