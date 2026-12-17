"""
Tests of the Walker S2's annotation: where its hands grasp, where it stands on the floor
and which of its joints the controller moves.
"""

from __future__ import annotations

import numpy as np
import pytest

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.robots.walker_s2 import (
    WalkerS2,
    WalkerS2Hand,
    WalkerS2Joint,
    WalkerS2Side,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

# %% helpers


def walker_s2_of(world: World) -> WalkerS2:
    """
    :return: The Walker S2 annotated in `world`.
    """
    [robot] = world.get_semantic_annotations_by_type(semantic_annotation_type=WalkerS2)
    return robot


def distance_to_tool_frame(hand: WalkerS2Hand, body: Body) -> float:
    """
    :return: How far the origin of `body` is from the tool frame of `hand`, in meters.
    """
    tool_T_body = np.linalg.inv(hand.tool_frame.global_pose.to_np()) @ (
        body.global_pose.to_np()
    )
    return float(np.linalg.norm(tool_T_body[:3, 3]))


# %% the hands


def test_closing_a_hand_brings_the_thumb_and_the_index_finger_to_its_tool_frame(
    walker_s2_world_copy: World,
):
    """
    The tool frame lies in the space the thumb and the fingers close around.
    """
    robot = walker_s2_of(walker_s2_world_copy)
    for arm in robot.all_arms:
        hand = arm.end_effector
        [index_finger] = [
            finger for finger in hand.fingers if "_index_" in finger.tip.name.name
        ]
        distances = {}
        for state_type in (GripperState.OPEN, GripperState.CLOSE):
            hand.get_joint_state_by_type(state_type=state_type).apply_to(
                world=walker_s2_world_copy
            )
            distances[state_type] = [
                distance_to_tool_frame(hand=hand, body=finger.tip)
                for finger in (hand.thumb, index_finger)
            ]

        for open_distance, closed_distance in zip(
            distances[GripperState.OPEN], distances[GripperState.CLOSE]
        ):
            assert closed_distance < open_distance


def test_a_hand_approaches_an_object_with_its_palm_ahead(
    walker_s2_world_copy: World,
):
    """
    Travelling along its approach axis, a hand brings its palm towards the object before
    the knuckles, so the palm lies behind the tool frame.
    """
    robot = walker_s2_of(walker_s2_world_copy)
    for arm in robot.all_arms:
        hand = arm.end_effector
        tool_P_palm = walker_s2_world_copy.transform(
            target_frame=hand.tool_frame,
            spatial_object=Point3Dimensional(reference_frame=hand.root),
        )

        assert float(tool_P_palm.to_np()[:3] @ hand.approach_axis.to_np()[:3]) < 0.0


def test_the_tool_frames_are_the_grippers_of_rep_120(walker_s2_world_copy: World):
    """
    As REP 120 names and orients a humanoid's gripper frames: x towards the object, y
    the direction the hand closes in.
    """
    robot = walker_s2_of(walker_s2_world_copy)
    for arm, name in zip(
        (robot.torso.left_arm, robot.torso.right_arm), ("l_gripper", "r_gripper")
    ):
        hand = arm.end_effector

        assert hand.tool_frame.name.name == name
        assert hand.approach_axis.to_np()[:3].tolist() == [1.0, 0.0, 0.0]
        assert hand.closing_axis.to_np()[:3].tolist() == [0.0, 1.0, 0.0]


# %% the base


def test_the_pelvis_is_a_mobile_base_driving_forward_along_its_x_axis(
    walker_s2_world_copy: World,
):
    """
    The robot is moved as a whole by an omnidirectional drive of its pelvis.
    """
    robot = walker_s2_of(walker_s2_world_copy)

    assert robot.mobile_base.root.name.name == "base_link"
    assert robot.mobile_base.forward_axis.to_np()[:3].tolist() == [1.0, 0.0, 0.0]


def test_each_sole_lies_flat_under_its_foot_as_rep_120_places_it(
    walker_s2_world_copy: World,
):
    """
    REP 120's sole frame is the foot's origin projected onto the surface the foot
    stands on: the lowest point of the foot lies in the sole's x-y plane, and the sole
    is turned like the foot.
    """
    base = walker_s2_of(walker_s2_world_copy).mobile_base
    for side in WalkerS2Side:
        sole = base.sole(side=side)
        foot = sole.parent_connection.parent
        foot_T_sole = walker_s2_world_copy.compute_forward_kinematics_np(
            root=foot, tip=sole
        )

        assert sole.name.name == side.sole_frame_name
        assert foot.name.name == side.foot_name
        assert foot_T_sole[:2, 3].tolist() == [0.0, 0.0]
        assert np.allclose(foot_T_sole[:3, :3], np.eye(3))
        assert foot.collision.bounding_box_collection_in_frame(
            reference_frame=sole
        ).bounding_box().min_z == pytest.approx(0.0, abs=1e-9)


def test_the_soles_are_level_when_the_robot_stands_straight(
    walker_s2_world_copy: World,
):
    """
    Standing straight, both feet are on the same floor, a millimetre apart at most as
    the two feet's meshes differ.
    """
    base = walker_s2_of(walker_s2_world_copy).mobile_base
    left, right = (
        walker_s2_world_copy.compute_forward_kinematics_np(
            root=base.root, tip=base.sole(side=side)
        )
        for side in (WalkerS2Side.LEFT, WalkerS2Side.RIGHT)
    )

    assert left[2, 3] == pytest.approx(right[2, 3], abs=1e-3)


def test_the_base_footprint_lies_midway_between_the_soles_turned_like_the_pelvis(
    walker_s2_world_copy: World,
):
    """
    REP 120's ``base_footprint``: midway between the feet, on the floor and upright,
    turned the way the pelvis faces.
    """
    robot = walker_s2_of(walker_s2_world_copy)
    robot.drive.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1.0, y=-2.0, yaw=0.7, reference_frame=robot.drive.parent
    )
    soles = [
        walker_s2_world_copy.compute_forward_kinematics_np(
            root=walker_s2_world_copy.root, tip=robot.mobile_base.sole(side=side)
        )
        for side in WalkerS2Side
    ]

    footprint = robot.mobile_base.base_footprint.to_np()

    assert np.allclose(footprint[:2, 3], np.mean([sole[:2, 3] for sole in soles], 0))
    assert footprint[2, 3] == pytest.approx(min(sole[2, 3] for sole in soles))
    assert np.allclose(
        footprint[:3, :3],
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(yaw=0.7).to_np()[
            :3, :3
        ],
    )


def test_the_base_footprint_stays_on_the_floor_when_a_foot_is_lifted(
    walker_s2_world_copy: World,
):
    """
    The floor is where the supporting leg rests: lifting the left foot leaves the
    ``base_footprint`` at the height of the right sole.
    """
    base = walker_s2_of(walker_s2_world_copy).mobile_base
    right_sole = base.sole(side=WalkerS2Side.RIGHT)
    standing_height = base.base_footprint.to_np()[2, 3]
    for joint, position in (
        (WalkerS2Joint.LEFT_HIP_PITCH, 0.6),
        (WalkerS2Joint.LEFT_KNEE_PITCH, -1.2),
    ):
        walker_s2_world_copy.get_connection_by_name(name=joint).position = position

    assert base.base_footprint.to_np()[2, 3] == pytest.approx(
        walker_s2_world_copy.compute_forward_kinematics_np(
            root=walker_s2_world_copy.root, tip=right_sole
        )[2, 3]
    )
    assert base.base_footprint.to_np()[2, 3] == pytest.approx(standing_height, abs=1e-3)


# %% the controlled joints


def test_the_controller_moves_every_joint_but_the_legs(walker_s2_world_copy: World):
    """
    The legs only carry the robot: the base is moved by its drive instead.
    """
    legs = {
        WalkerS2Joint.LEFT_HIP_ROLL,
        WalkerS2Joint.LEFT_HIP_YAW,
        WalkerS2Joint.LEFT_HIP_PITCH,
        WalkerS2Joint.LEFT_KNEE_PITCH,
        WalkerS2Joint.LEFT_ANKLE_PITCH,
        WalkerS2Joint.LEFT_ANKLE_ROLL,
        WalkerS2Joint.RIGHT_HIP_ROLL,
        WalkerS2Joint.RIGHT_HIP_YAW,
        WalkerS2Joint.RIGHT_HIP_PITCH,
        WalkerS2Joint.RIGHT_KNEE_PITCH,
        WalkerS2Joint.RIGHT_ANKLE_PITCH,
        WalkerS2Joint.RIGHT_ANKLE_ROLL,
    }

    controlled = {
        joint
        for joint in WalkerS2Joint
        if walker_s2_world_copy.get_connection_by_name(
            name=joint.value
        ).dof.has_hardware_interface
    }

    assert controlled == set(WalkerS2Joint) - legs
