"""
Tests for the plane the HSR's arm swings its hand in, which tells how far ahead of the
HSR's root its arm puts the tool frame, and with which joint positions.
"""

from __future__ import annotations

import numpy as np
import pytest

from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.robots.exceptions import HSRBToolFrameHeightUnreachableError
from semantic_digital_twin.robots.hsrb import HSRBJoint
from semantic_digital_twin.robots.hsrb_arm_plane import HSRBArmPlane

# %% a pose the arm reaches


@pytest.fixture(scope="module")
def arm_plane() -> HSRBArmPlane:
    return HSRBArmPlane()


def tool_frame_pose(arm_plane: HSRBArmPlane) -> np.ndarray:
    """
    :return: Where the tool frame of the arm plane's HSR stands, relative to its root.
    """
    return arm_plane.world.compute_forward_kinematics_np(
        arm_plane.robot.root, arm_plane.robot.end_effector.tool_frame
    ).copy()


@pytest.fixture(
    scope="module",
    params=[0.0, 0.8],
    ids=["hand_not_rolled", "hand_rolled"],
)
def reached_pose(arm_plane, request) -> np.ndarray:
    """
    Where the tool frame stands, relative to the HSR's root, with the arm lifted half
    way, flexed forward, the hand tilted down a little and rolled by the parameter.
    """
    JointState.from_str_dict(
        {
            HSRBJoint.ARM_LIFT: 0.3,
            HSRBJoint.ARM_FLEX: -1.2,
            HSRBJoint.ARM_ROLL: 0.0,
            HSRBJoint.WRIST_FLEX: -0.6,
            HSRBJoint.WRIST_ROLL: request.param,
        },
        arm_plane.world,
    ).apply_to(arm_plane.world)
    return tool_frame_pose(arm_plane)


# %% putting the hand at a pose


def test_the_joint_state_found_puts_the_tool_frame_at_the_pose(arm_plane, reached_pose):
    arm_plane.joint_state_reaching(base_T_tool=reached_pose).apply_to(arm_plane.world)

    reached = tool_frame_pose(arm_plane)
    assert (
        np.linalg.norm(reached[:3, 3] - reached_pose[:3, 3])
        <= arm_plane.reach_resolution
    )
    assert reached[:3, :3] == pytest.approx(reached_pose[:3, :3], abs=0.02)


def test_a_tool_frame_height_beyond_the_arm_lift_has_no_joint_state(
    arm_plane, reached_pose
):
    too_high = reached_pose.copy()
    too_high[2, 3] += 2.0

    with pytest.raises(HSRBToolFrameHeightUnreachableError):
        arm_plane.joint_state_reaching(base_T_tool=too_high)


# %% how far ahead the arm reaches


def test_the_reach_at_a_reached_pose_includes_its_distance_ahead(
    arm_plane, reached_pose
):
    reach = arm_plane.compute_reach(
        tool_height=reached_pose[2, 3], base_R_tool=reached_pose[:3, :3]
    )

    assert reach.reaches(distance_ahead=reached_pose[0, 3]) is True


def test_the_reach_at_a_reached_pose_excludes_a_distance_beyond_the_arm(
    arm_plane, reached_pose
):
    reach = arm_plane.compute_reach(
        tool_height=reached_pose[2, 3], base_R_tool=reached_pose[:3, :3]
    )

    assert reach.reaches(distance_ahead=max(reach.distances_ahead) + 0.1) is False


def test_the_reach_at_a_height_beyond_the_arm_lift_reaches_nowhere(
    arm_plane, reached_pose
):
    reach = arm_plane.compute_reach(
        tool_height=reached_pose[2, 3] + 2.0, base_R_tool=reached_pose[:3, :3]
    )

    assert reach.distances_ahead == []
