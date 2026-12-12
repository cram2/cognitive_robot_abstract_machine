"""
Tests for the :class:`Airplane` semantic annotation and the parts attached to it during
its assembly.
"""

from __future__ import annotations

import numpy as np
import pytest

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Airplane,
    CockpitWindow,
    LandingGear,
    MotorGrill,
    Propeller,
    RearWing,
    UnderBody,
    Wheel,
    Wing,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale

# %% World setup


@pytest.fixture
def world_with_root() -> World:
    """
    A world that holds nothing but its root body.
    """
    return World.create_with_root_body(root_body_name="root")


# %% An airplane of its upper body alone


def test_an_airplane_of_its_upper_body_alone_has_no_parts(
    world_with_root: World,
) -> None:
    """
    Verify an :class:`Airplane` built on its upper body alone is valid and has none of
    its parts yet.
    """
    with world_with_root.modify_world():
        airplane = Airplane.create_with_new_body_in_world(
            name="upper_body", world=world_with_root
        )

    assert airplane.wings == []
    assert airplane.rear_wings == []
    assert airplane.motor_grills == []
    assert airplane.landing_gear is None
    assert airplane.under_body is None
    assert airplane.wheels == []
    assert airplane.propellers == []
    assert airplane.cockpit_windows == []


# %% Attaching parts


def test_each_attached_part_lands_in_the_field_of_its_kind(
    assembled_airplane_world: World,
) -> None:
    """
    Verify attaching a part puts it in the one field of its kind, so that a
    :class:`RearWing` is among the rear wings and never among the wings.
    """
    world = assembled_airplane_world
    [airplane] = world.get_semantic_annotations_by_type(
        semantic_annotation_type=Airplane
    )
    [landing_gear] = world.get_semantic_annotations_by_type(
        semantic_annotation_type=LandingGear
    )
    [under_body] = world.get_semantic_annotations_by_type(
        semantic_annotation_type=UnderBody
    )

    assert airplane.wings == world.get_semantic_annotations_by_type(
        semantic_annotation_type=Wing
    )
    assert airplane.rear_wings == world.get_semantic_annotations_by_type(
        semantic_annotation_type=RearWing
    )
    assert airplane.motor_grills == world.get_semantic_annotations_by_type(
        semantic_annotation_type=MotorGrill
    )
    assert airplane.landing_gear is landing_gear
    assert airplane.under_body is under_body
    assert airplane.wheels == world.get_semantic_annotations_by_type(
        semantic_annotation_type=Wheel
    )
    assert airplane.propellers == world.get_semantic_annotations_by_type(
        semantic_annotation_type=Propeller
    )
    assert airplane.cockpit_windows == world.get_semantic_annotations_by_type(
        semantic_annotation_type=CockpitWindow
    )


def test_every_attached_part_hangs_from_the_upper_body(
    assembled_airplane_world: World,
) -> None:
    """
    Verify every attached part becomes a kinematic child of the upper body, so that it
    moves with the airplane.
    """
    [airplane] = assembled_airplane_world.get_semantic_annotations_by_type(
        semantic_annotation_type=Airplane
    )

    assert {part.root.parent_kinematic_structure_entity for part in airplane.parts} == {
        airplane.root
    }


def test_an_attached_part_keeps_its_pose(world_with_root: World) -> None:
    """
    Verify attaching a part changes what it belongs to, not where it is.
    """
    world_root_T_wing = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0.1, y=-0.2, z=0.3, yaw=0.5
    )
    with world_with_root.modify_world():
        airplane = Airplane.create_with_new_body_in_world(
            name="upper_body",
            world=world_with_root,
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1.0, yaw=1.0
            ),
        )
        wing = Wing.create_with_new_body_in_world(
            name="wing", world=world_with_root, world_root_T_self=world_root_T_wing
        )
        airplane.add(part=wing)

    np.testing.assert_allclose(
        wing.global_transform.to_np(), world_root_T_wing.to_np(), atol=1e-9
    )


# %% Grasping


def test_the_grasp_surface_of_an_airplane_covers_its_attached_parts(
    world_with_root: World,
) -> None:
    """
    Verify the grasp surface of an :class:`Airplane` spans its upper body and the parts
    attached to it, in the frame of the upper body.
    """
    upper_body_scale = Scale(x=0.2, y=0.06, z=0.06)
    wing_scale = Scale(x=0.06, y=0.3, z=0.01)
    world_root_T_upper_body = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1.0
    )
    upper_body_T_wing = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0.02, z=0.05
    )
    with world_with_root.modify_world():
        airplane = Airplane.create_with_new_body_in_world(
            name="upper_body",
            world=world_with_root,
            scale=upper_body_scale,
            world_root_T_self=world_root_T_upper_body,
        )
        wing = Wing.create_with_new_body_in_world(
            name="wing",
            world=world_with_root,
            scale=wing_scale,
            world_root_T_self=world_root_T_upper_body @ upper_body_T_wing,
        )
        airplane.add(part=wing)

    upper_body_half_extent = (
        np.array([upper_body_scale.x, upper_body_scale.y, upper_body_scale.z]) / 2
    )
    wing_half_extent = np.array([wing_scale.x, wing_scale.y, wing_scale.z]) / 2
    upper_body_P_wing = upper_body_T_wing.position.to_np()[:3]
    np.testing.assert_allclose(
        airplane.grasp_surface().bounds,
        [
            np.minimum(-upper_body_half_extent, upper_body_P_wing - wing_half_extent),
            np.maximum(upper_body_half_extent, upper_body_P_wing + wing_half_extent),
        ],
        atol=1e-9,
    )


@pytest.mark.parametrize(
    "annotation_type",
    [
        Airplane,
        Wing,
        RearWing,
        MotorGrill,
        LandingGear,
        UnderBody,
        CockpitWindow,
        Wheel,
        Propeller,
    ],
)
def test_an_airplane_annotation_is_grasped_at_its_surface_while_no_model_is_given(
    world_with_root: World, annotation_type: type[IsGraspable]
) -> None:
    """
    Verify the airplane and each of its parts offer grasps drawn from their surface
    instead of grasps at their origin, which a hollow shell or a frame leaves empty.
    """
    scale = Scale(x=0.2, y=0.06, z=0.06)
    with world_with_root.modify_world():
        annotation = annotation_type.create_with_new_body_in_world(
            name=annotation_type.__name__, world=world_with_root, scale=scale
        )
    half_extents = scale.to_np()[:3] / 2

    grasps = annotation.grasp_candidates()

    assert len(grasps) == annotation.grasp_candidate_count
    for grasp in grasps:
        position = grasp.grasp_pose.to_np()[:3, 3]
        assert np.all(np.abs(position) <= half_extents + 1e-9)
        assert not np.allclose(position, 0.0)
