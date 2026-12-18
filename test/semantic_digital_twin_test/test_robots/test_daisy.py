"""
Tests of the DAiSy robot description.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.robots.griplink_gripper import (
    GriplinkFlexConfiguration,
    GriplinkPresetConfiguration,
)
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% griplink configurations


def test_daisy_grippers_build_griplink_configurations(daisy_world):
    """
    Both DAiSy end effectors build griplink-specific configurations from their declared
    states, so generic actions produce robot-appropriate configurations without naming
    the robot.
    """
    daisy = daisy_world.get_semantic_annotations_by_type(
        semantic_annotation_type=DAiSy
    )[0]

    for end_effector in daisy.all_end_effectors:
        open_configuration = end_effector.default_configuration(
            state_type=GripperState.OPEN
        )
        close_configuration = end_effector.default_configuration(
            state_type=GripperState.CLOSE
        )
        flex_close_configuration = end_effector.default_configuration(
            state_type=GripperState.FLEXCLOSE
        )

        assert isinstance(open_configuration, GriplinkPresetConfiguration)
        assert isinstance(close_configuration, GriplinkPresetConfiguration)
        assert isinstance(flex_close_configuration, GriplinkFlexConfiguration)


# %% action topics


@pytest.mark.parametrize(
    "state", [GripperState.OPEN, GripperState.CLOSE, GripperState.FLEXCLOSE]
)
def test_daisy_grippers_serve_each_state_under_the_topic_of_its_griplink_endpoint(
    daisy_world, state
):
    daisy = daisy_world.get_semantic_annotations_by_type(
        semantic_annotation_type=DAiSy
    )[0]

    for end_effector in daisy.all_end_effectors:
        assert (
            end_effector.action_topic_serving(state_type=state)
            == end_effector.griplink_endpoint(state_type=state).action_topic
        )


def test_daisy_grippers_serve_no_state_without_a_griplink_endpoint(daisy_world):
    daisy = daisy_world.get_semantic_annotations_by_type(
        semantic_annotation_type=DAiSy
    )[0]

    for end_effector in daisy.all_end_effectors:
        assert end_effector.action_topic_serving(state_type=None) is None


# %% finger pads


@pytest.mark.parametrize("state_type", [GripperState.OPEN, GripperState.CLOSE])
def test_daisy_fingers_stand_evenly_around_the_grasp_point(
    daisy_world_copy, state_type
):
    """
    Seen from the point a grasp is aimed at, the finger meshes stand half the gripper's
    separation away on either side, up to the depth of the groove in their pads.
    """
    groove_depth = 0.002
    [daisy] = daisy_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=DAiSy
    )

    for side, gripper in (
        ("left", daisy.left_arm.end_effector),
        ("right", daisy.right_arm.end_effector),
    ):
        gripper.get_joint_state_by_type(state_type=state_type).apply_to(
            world=daisy_world_copy
        )
        tool_P_grasp = gripper.tool_P_grasp_when_closed.to_np()[:3].ravel()
        towards_finger = gripper.closing_axis.to_np()[:3].ravel()
        for finger, direction in (
            ("left", towards_finger),
            ("right", -towards_finger),
        ):
            fingertip = daisy_world_copy.get_body_by_name(
                name=f"{side}_gripper_{finger}_finger_tip_link"
            )
            mesh = fingertip.collision.combined_mesh.copy()
            mesh.apply_transform(
                daisy_world_copy.compute_forward_kinematics(
                    root=gripper.tool_frame, tip=fingertip
                ).to_np()
            )
            hits, _, _ = mesh.ray.intersects_location(
                [tool_P_grasp], [direction], multiple_hits=False
            )

            [distance] = np.linalg.norm(hits - tool_P_grasp, axis=1)
            assert distance == pytest.approx(
                gripper.fingertips.separation / 2, abs=groove_depth
            )


def test_daisy_finger_pads_are_not_checked_for_collisions(daisy_world_copy):
    """
    The fingertips' meshes, not the pads, keep the fingers off everything else.
    """
    [daisy] = daisy_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=DAiSy
    )
    pads = {
        finger.tip
        for end_effector in daisy.all_end_effectors
        for finger in end_effector.fingers
    }
    fingertips = {pad.parent_kinematic_structure_entity for pad in pads}
    obstacle = Body(
        name=PrefixedName(name="obstacle"),
        collision=ShapeCollection(shapes=[Box(scale=Scale(x=0.1, y=0.1, z=0.1))]),
    )
    with daisy_world_copy.modify_world():
        daisy_world_copy.add_connection(
            connection=FixedConnection(parent=daisy_world_copy.root, child=obstacle)
        )
    collision_manager = daisy_world_copy.collision_manager

    collision_manager.update_collision_matrix()

    checked_pairs = [
        {check.body_a, check.body_b}
        for check in collision_manager.collision_matrix.collision_checks
    ]
    assert not [pair for pair in checked_pairs if pads & pair]
    assert all({fingertip, obstacle} in checked_pairs for fingertip in fingertips)


def test_daisy_finger_pads_are_drawn_fully_transparent(daisy_world):
    [daisy] = daisy_world.get_semantic_annotations_by_type(
        semantic_annotation_type=DAiSy
    )

    for end_effector in daisy.all_end_effectors:
        for finger in end_effector.fingers:
            [pad_shape] = finger.tip.collision.shapes
            assert pad_shape.color.opacity == 0.0


# %% importing without ROS


def test_daisy_is_importable_without_griplink_interfaces():
    """
    The DAiSy robot description loads in a process without the ROS griplink action
    package, so code and tests that never command the real grippers run without ROS.
    """
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).parent / "daisy_import_without_griplink_interfaces.py"),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == DAiSy.__name__
