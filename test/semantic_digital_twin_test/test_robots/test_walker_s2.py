"""
Tests of the Walker S2's annotation: where its hands grasp and which of its joints the
controller moves.
"""

from __future__ import annotations

import numpy as np
import pytest

from krrood_spatial_math.spatial_types import Point3Dimensional
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.robots.walker_s2 import (
    WalkerS2,
    WalkerS2BackRearCamera,
    WalkerS2Camera,
    WalkerS2Hand,
    WalkerS2HeadFisheyeLeftCamera,
    WalkerS2HeadFisheyeRightCamera,
    WalkerS2HeadStereoLeftCamera,
    WalkerS2HeadStereoRightCamera,
    WalkerS2Joint,
    WalkerS2WaistFrontCamera,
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


# %% the cameras


def camera_of(robot: WalkerS2, camera_type: type[WalkerS2Camera]) -> WalkerS2Camera:
    """
    :return: The camera of `robot` of type `camera_type`.
    """
    [camera] = [sensor for sensor in robot.sensors if type(sensor) is camera_type]
    return camera


def pelvis_T_optical(robot: WalkerS2, camera: WalkerS2Camera) -> np.ndarray:
    """
    :return: The pose of the camera's optical frame relative to the pelvis.
    """
    return np.linalg.inv(robot.root.global_pose.to_np()) @ (
        camera.root.global_pose.to_np()
    )


def test_the_left_head_stereo_camera_is_the_default_of_six_cameras(
    walker_s2_world_copy: World,
):
    """
    UBTECH's USD stage mounts six cameras; the robot sees through its left eye.
    """
    robot = walker_s2_of(walker_s2_world_copy)

    assert {type(sensor) for sensor in robot.sensors} == {
        WalkerS2HeadStereoLeftCamera,
        WalkerS2HeadStereoRightCamera,
        WalkerS2HeadFisheyeLeftCamera,
        WalkerS2HeadFisheyeRightCamera,
        WalkerS2WaistFrontCamera,
        WalkerS2BackRearCamera,
    }
    assert type(robot.get_default_camera()) is WalkerS2HeadStereoLeftCamera


@pytest.mark.parametrize(
    ("camera_type", "viewing_direction", "right_direction"),
    [
        (WalkerS2HeadStereoLeftCamera, [1, 0, 0], [0, -1, 0]),
        (WalkerS2HeadStereoRightCamera, [1, 0, 0], [0, -1, 0]),
        (WalkerS2HeadFisheyeLeftCamera, [0, 1, 0], [1, 0, 0]),
        (WalkerS2HeadFisheyeRightCamera, [0, -1, 0], [-1, 0, 0]),
        (WalkerS2WaistFrontCamera, [0.6993, 0, -0.7148], [0, -1, 0]),
        (WalkerS2BackRearCamera, [-0.6992, 0, -0.715], [0, 1, 0]),
    ],
)
def test_each_camera_looks_where_the_usd_stage_points_it(
    walker_s2_world_copy: World,
    camera_type: type[WalkerS2Camera],
    viewing_direction: list[float],
    right_direction: list[float],
):
    """
    An optical frame looks along its z axis with its x axis to the image's right; the
    head stereo pair looks ahead, the fisheyes to the sides, the waist cameras down, the
    head ones tilted with the head as the URDF tilts it, by 0.0065 rad.
    """
    robot = walker_s2_of(walker_s2_world_copy)
    pose = pelvis_T_optical(robot, camera_of(robot, camera_type))

    np.testing.assert_allclose(pose[:3, 2], viewing_direction, atol=1e-2)
    np.testing.assert_allclose(pose[:3, 0], right_direction, atol=1e-2)


def test_the_head_stereo_cameras_are_a_pair_6_4_cm_apart(walker_s2_world_copy: World):
    """
    Seen from the pelvis, the left eye is to the left of the right one, at its height.
    """
    robot = walker_s2_of(walker_s2_world_copy)
    left = pelvis_T_optical(robot, camera_of(robot, WalkerS2HeadStereoLeftCamera))
    right = pelvis_T_optical(robot, camera_of(robot, WalkerS2HeadStereoRightCamera))

    assert left[1, 3] - right[1, 3] == pytest.approx(0.064, abs=1e-3)
    assert left[2, 3] == pytest.approx(right[2, 3], abs=1e-3)


def test_the_default_camera_sees_from_about_eye_height_as_the_waist_bends(
    walker_s2_world_copy: World,
):
    """
    Upright, the left eye is about 1.69 m above the soles; as it sits ahead of the
    waist's axis, leaning back raises it a little and bending forward lowers it a lot.
    """
    camera = walker_s2_of(walker_s2_world_copy).get_default_camera()

    assert 1.69 < camera.maximal_height < 1.71
    assert camera.minimal_height < 1.69 - 0.3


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
