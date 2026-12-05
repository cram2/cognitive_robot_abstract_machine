"""
Tests for the plane the HSR's arm swings its hand in, which tells how far ahead of the
HSR's root its arm puts the tool frame, and with which joint positions.
"""

from __future__ import annotations

import pytest
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)

from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.robots.exceptions import HSRBToolFrameHeightUnreachableError
from semantic_digital_twin.robots.hsrb import HSRB, HSRBJoint
from semantic_digital_twin.robots.hsrb_arm_plane import HSRBArmPlane

# %% a pose the arm reaches


@pytest.fixture(scope="module")
def arm_plane() -> HSRBArmPlane:
    return HSRBArmPlane()


def tool_frame_pose(robot: HSRB) -> HomogeneousTransformationMatrix3Dimensional:
    """
    :return: Where the tool frame of ``robot`` stands, relative to its root.
    """
    return robot._world.compute_forward_kinematics(
        root=robot.root, tip=robot.end_effector.tool_frame
    )


@pytest.fixture(
    scope="module",
    params=[0.0, 0.8],
    ids=["hand_not_rolled", "hand_rolled"],
)
def reached_pose(request) -> HomogeneousTransformationMatrix3Dimensional:
    """
    Where the tool frame of an HSR in a world of its own stands, relative to its root,
    with the arm lifted half way, flexed forward, the hand tilted down a little and
    rolled by the parameter.
    """
    robot = HSRB.from_description()
    JointState.from_str_dict(
        mapping={
            HSRBJoint.ARM_LIFT: 0.3,
            HSRBJoint.ARM_FLEX: -1.2,
            HSRBJoint.ARM_ROLL: 0.0,
            HSRBJoint.WRIST_FLEX: -0.6,
            HSRBJoint.WRIST_ROLL: request.param,
        },
        world=robot._world,
    ).apply_to(world=robot._world)
    return tool_frame_pose(robot)


def raised(
    pose: HomogeneousTransformationMatrix3Dimensional, *, height: float
) -> HomogeneousTransformationMatrix3Dimensional:
    """
    :return: ``pose`` moved ``height`` straight up in the frame it is given in.
    """
    return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        z=height, reference_frame=pose.reference_frame
    ) @ HomogeneousTransformationMatrix3Dimensional(data=pose)


# %% putting the hand at a pose


def test_the_joint_state_found_puts_the_tool_frame_at_the_pose(arm_plane, reached_pose):
    arm_plane.joint_state_reaching(root_T_tool=reached_pose).apply_to(
        world=arm_plane.world
    )

    reached = tool_frame_pose(arm_plane.robot)
    assert (
        float(
            (
                reached.position
                - HomogeneousTransformationMatrix3Dimensional(
                    data=reached_pose, reference_frame=arm_plane.robot.root
                ).position
            ).norm()
        )
        <= arm_plane.reach_resolution
    )
    assert reached.rotation_matrix.to_np() == pytest.approx(
        reached_pose.rotation_matrix.to_np(), abs=0.02
    )


def test_a_tool_frame_height_beyond_the_arm_lift_has_no_joint_state(
    arm_plane, reached_pose
):
    with pytest.raises(HSRBToolFrameHeightUnreachableError):
        arm_plane.joint_state_reaching(root_T_tool=raised(reached_pose, height=2.0))


# %% how far ahead the arm reaches


def test_the_reach_at_a_reached_pose_includes_its_distance_ahead(
    arm_plane, reached_pose
):
    reach = arm_plane.compute_reach(
        tool_height=float(reached_pose.position.z),
        root_R_tool=reached_pose.rotation_matrix,
    )

    assert reach.reaches(distance_ahead=float(reached_pose.position.x)) is True


def test_the_reach_at_a_reached_pose_excludes_a_distance_beyond_the_arm(
    arm_plane, reached_pose
):
    reach = arm_plane.compute_reach(
        tool_height=float(reached_pose.position.z),
        root_R_tool=reached_pose.rotation_matrix,
    )

    assert reach.reaches(distance_ahead=max(reach.distances_ahead) + 0.1) is False


def test_the_reach_at_a_height_beyond_the_arm_lift_reaches_nowhere(
    arm_plane, reached_pose
):
    reach = arm_plane.compute_reach(
        tool_height=float(raised(reached_pose, height=2.0).position.z),
        root_R_tool=reached_pose.rotation_matrix,
    )

    assert reach.distances_ahead == []
