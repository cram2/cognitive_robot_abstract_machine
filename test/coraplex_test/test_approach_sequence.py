"""
Tests of the poses an action passes through to grasp an object: before, at and after the
grasp.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from coraplex.robot_plans.actions.base import SequentialAction
from coraplex.robot_plans.mixins import HasGraspApproach
from cramph.node import StatechartNode
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.semantic_annotations import Milk
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from krrood_spatial_math.spatial_types import (
    Pose3Dimensional,
    RotationMatrix,
    Vector3Dimensional,
)
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% an action approaching grasps


@dataclass(eq=False, repr=False, kw_only=True)
class GraspApproachingAction(HasGraspApproach, SequentialAction):
    """
    An action that approaches grasps with the default clearance and retreat distance,
    and has no steps of its own.
    """

    def create_steps(self) -> list[StatechartNode]:
        return []


# %% fixtures

BOX_SCALE = Scale(x=0.1, y=0.2, z=0.3)
"""
Extents of the box the approach sequence has to clear.
"""


@pytest.fixture
def boxed_pr2_world(simple_pr2_context):
    """
    A PR2 next to a graspable box of known extents, a meter above the world root.
    """
    world, robot, extensions = simple_pr2_context
    with world.modify_world():
        box = Body(
            name=PrefixedName(name="approach_box"),
            collision=ShapeCollection(shapes=[Box(scale=BOX_SCALE)]),
        )
        connection = Connection6DoF.create_with_dofs(
            world=world, parent=world.root, child=box
        )
        world.add_connection(connection=connection)
        connection.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=0, z=1, reference_frame=world.root
        )
        graspable = Milk(root=box)
        world.add_semantic_annotation(semantic_annotation=graspable)
    return world, robot, graspable


def grasp_at_origin(graspable) -> GraspCandidate:
    """
    :param graspable: The annotation of the object to grasp.
    :return: A grasp at the object's origin, approaching along the body's x-axis.
    """
    return GraspCandidate.from_body_origin(graspable=graspable)


def grasp_from_above(graspable) -> GraspCandidate:
    """
    :param graspable: The annotation of the object to grasp.
    :return: A grasp on the top face of the box, reached straight down with the fingers
        closing along the body's x-axis, so its own z-axis lies flat.
    """
    return GraspCandidate(
        graspable=graspable,
        grasp_pose=Pose3Dimensional(
            position=Vector3Dimensional(0, 0, BOX_SCALE.z / 2).point_3_dimensional,
            orientation=RotationMatrix.from_vectors(
                x=Vector3Dimensional.NEGATIVE_Z(), y=Vector3Dimensional.X()
            ).quaternion,
            reference_frame=graspable.root,
        ),
    )


# %% approach sequences


def _fingers_at(goal, end_effector) -> np.ndarray:
    """
    :param goal: A tool frame goal, in the grasp frame's own reference frame.
    :param end_effector: The end effector the goal is for.
    :return: Where the point its fingers meet at lands once the goal is reached, which
        is what the sequence aims and so what the clearances are measured at.
    """
    reached = goal.to_coordinate_change().to_np()
    tool_P_grasp = end_effector.tool_P_grasp_when_closed.to_np()[:3].ravel()
    return reached[:3, :3] @ tool_P_grasp + reached[:3, 3]


def test_pre_grasp_pose_clears_the_body_it_grasps(boxed_pr2_world):
    """
    A grasp at the body's own origin has to be approached from outside the body, so the
    pre-grasp pose stands off by half of it plus the clearance.
    """
    _, robot, graspable = boxed_pr2_world
    end_effector = robot.left_arm.end_effector
    action = GraspApproachingAction()

    origin_grasp = grasp_at_origin(graspable)
    poses = action.grasp_pose_sequence(
        reference_T_grasp=origin_grasp.grasp_pose,
        end_effector=end_effector,
        grasp_candidate=origin_grasp,
    )

    expected_standoff = BOX_SCALE.x / 2 + action.approach_clearance
    np.testing.assert_allclose(
        _fingers_at(poses.pre_grasp, end_effector),
        [-expected_standoff, 0, 0],
        atol=1e-9,
    )


def test_pre_grasp_pose_of_a_surface_grasp_only_adds_the_clearance(boxed_pr2_world):
    """
    A grasp already on the body's surface, approached from outside it, needs nothing
    beyond the clearance -- this is what lets a bowl be grasped at its rim.
    """
    _, robot, graspable = boxed_pr2_world
    end_effector = robot.left_arm.end_effector
    action = GraspApproachingAction()
    surface_grasp = grasp_from_above(graspable)

    poses = action.grasp_pose_sequence(
        reference_T_grasp=surface_grasp.grasp_pose,
        end_effector=end_effector,
        grasp_candidate=surface_grasp,
    )

    np.testing.assert_allclose(
        _fingers_at(poses.pre_grasp, end_effector),
        [0, 0, BOX_SCALE.z / 2 + action.approach_clearance],
        atol=1e-9,
    )


def test_a_body_without_collision_is_approached_from_the_clearance_alone(
    boxed_pr2_world,
):
    """
    A body without collision geometry has no boundary for the gripper to stay out of.
    """
    world, _, _ = boxed_pr2_world
    with world.modify_world():
        body = Body(name=PrefixedName(name="no_collision_box"))
        world.add_connection(connection=FixedConnection(parent=world.root, child=body))
        graspable = Milk(root=body)
        world.add_semantic_annotation(semantic_annotation=graspable)
    action = GraspApproachingAction()

    assert action._approach_distance(
        grasp_candidate=grasp_at_origin(graspable)
    ) == pytest.approx(action.approach_clearance)


def test_a_grasp_outside_the_body_is_approached_from_the_clearance_alone(
    boxed_pr2_world,
):
    """
    A grasp in front of the body's face is already outside it, so there is nothing to
    retrace before the clearance.
    """
    _, _, graspable = boxed_pr2_world
    action = GraspApproachingAction()
    in_front = GraspCandidate(
        graspable=graspable,
        grasp_pose=Pose3Dimensional(
            position=Vector3Dimensional(-BOX_SCALE.x, 0, 0).point_3_dimensional,
            reference_frame=graspable.root,
        ),
    )

    assert action._approach_distance(grasp_candidate=in_front) == pytest.approx(
        action.approach_clearance
    )


def test_a_diagonal_approach_leaves_the_body_through_its_nearest_face(
    boxed_pr2_world,
):
    """
    Approached at an angle, the gripper leaves the box through whichever face it meets
    first, here the narrow one along x.
    """
    _, _, graspable = boxed_pr2_world
    action = GraspApproachingAction()
    diagonal = GraspCandidate(
        graspable=graspable,
        grasp_pose=Pose3Dimensional(
            orientation=RotationMatrix.from_rpy(yaw=np.pi / 4).quaternion,
            reference_frame=graspable.root,
        ),
    )

    assert action._approach_distance(grasp_candidate=diagonal) == pytest.approx(
        BOX_SCALE.x / 2 * np.sqrt(2) + action.approach_clearance
    )


def test_grasp_pose_is_the_middle_of_the_sequence(boxed_pr2_world):
    """
    The grasp pose of the sequence puts the tool frame where the grasp needs it.
    """
    _, robot, graspable = boxed_pr2_world
    end_effector = robot.left_arm.end_effector
    grasp = grasp_at_origin(graspable)

    approach = GraspApproachingAction()
    poses = approach.grasp_pose_sequence(
        reference_T_grasp=grasp.grasp_pose,
        end_effector=end_effector,
        grasp_candidate=grasp,
    )

    np.testing.assert_allclose(
        poses.grasp.to_np(),
        end_effector.tool_frame_goal_for_grasp(grasp_pose=grasp.grasp_pose).to_np(),
        atol=1e-9,
    )


@pytest.mark.parametrize(
    "grasp_on",
    [grasp_at_origin, grasp_from_above],
    ids=["approached-sideways", "approached-from-above"],
)
def test_retreat_pose_rises_along_the_world_z_axis(boxed_pr2_world, grasp_on):
    """
    The object is lifted straight up off its support, whichever way the grasp frame is
    turned, so a grasp taken from above does not drag it sideways.
    """
    world, robot, graspable = boxed_pr2_world
    action = GraspApproachingAction()
    grasp = grasp_on(graspable)

    poses = action.grasp_pose_sequence(
        reference_T_grasp=grasp.grasp_pose,
        end_effector=robot.left_arm.end_effector,
        grasp_candidate=grasp,
    )

    world_P_grasp = world.transform(
        spatial_object=grasp.grasp_pose.to_coordinate_change(), target_frame=world.root
    ).to_np()
    world_P_retreat = world.transform(
        spatial_object=poses.retreat.to_coordinate_change(), target_frame=world.root
    ).to_np()
    np.testing.assert_allclose(
        world_P_retreat[:3, 3] - world_P_grasp[:3, 3],
        [0, 0, action.retreat_distance],
        atol=1e-9,
    )


def test_retreat_pose_keeps_the_grasp_orientation(boxed_pr2_world):
    """
    Retreating from a grasp keeps the gripper turned as it was at the grasp.
    """
    _, robot, graspable = boxed_pr2_world

    approach = GraspApproachingAction()
    origin_grasp = grasp_at_origin(graspable)
    poses = approach.grasp_pose_sequence(
        reference_T_grasp=origin_grasp.grasp_pose,
        end_effector=robot.left_arm.end_effector,
        grasp_candidate=origin_grasp,
    )

    np.testing.assert_allclose(
        poses.retreat.rotation_matrix.to_np(),
        poses.grasp.rotation_matrix.to_np(),
        atol=1e-9,
    )


def test_sequence_without_a_body_stands_off_by_the_clearance_alone(boxed_pr2_world):
    """
    Without a body to clear, the gripper stands off from the grasp by the approach
    clearance alone.
    """
    _, robot, graspable = boxed_pr2_world
    action = GraspApproachingAction()

    end_effector = robot.left_arm.end_effector
    poses = action.grasp_pose_sequence(
        reference_T_grasp=grasp_at_origin(graspable).grasp_pose,
        end_effector=end_effector,
    )

    np.testing.assert_allclose(
        _fingers_at(poses.pre_grasp, end_effector),
        [-action.approach_clearance, 0, 0],
        atol=1e-9,
    )


# %% the same sequence for grippers of different conventions


def _assert_the_gripper_approaches_along_the_grasp(world, end_effector) -> None:
    """
    Assert that the grasp goal turns `end_effector`'s own approach axis onto the grasp
    frame's x-axis, and that the pre-grasp pose lies back along it.
    """
    graspable = Milk(root=world.root)
    grasp = grasp_at_origin(graspable)
    action = GraspApproachingAction()

    poses = action.grasp_pose_sequence(
        reference_T_grasp=grasp.grasp_pose,
        end_effector=end_effector,
        grasp_candidate=grasp,
    )

    root_R_tool = poses.grasp.rotation_matrix.to_np()[:3, :3]
    np.testing.assert_allclose(
        root_R_tool @ end_effector.approach_axis.to_np()[:3], [1, 0, 0], atol=1e-9
    )
    np.testing.assert_allclose(
        _fingers_at(poses.pre_grasp, end_effector),
        [-action._approach_distance(grasp_candidate=grasp), 0, 0],
        atol=1e-9,
    )


def test_a_pr2_gripper_approaches_along_the_grasp(boxed_pr2_world):
    world, robot, _ = boxed_pr2_world
    _assert_the_gripper_approaches_along_the_grasp(world, robot.left_arm.end_effector)


def test_a_tracy_gripper_approaches_along_the_grasp(tracy_world):
    """
    Tracy's gripper points along its tool frame's z-axis rather than its x-axis, and the
    sequence has to follow it all the same.
    """
    tracy = tracy_world.get_semantic_annotations_by_type(
        semantic_annotation_type=Tracy
    )[0]
    _assert_the_gripper_approaches_along_the_grasp(
        tracy_world, tracy.left_arm.end_effector
    )


# %% which point of the gripper the sequence is aimed at


def test_a_grasp_is_aimed_at_the_point_the_fingers_meet_at(boxed_pr2_world):
    """
    A gripper's tool frame need not sit where its fingers meet, so the sequence aims the
    point they meet at rather than the tool frame itself.
    """
    _, robot, graspable = boxed_pr2_world
    end_effector = robot.left_arm.end_effector
    grasp = grasp_at_origin(graspable)

    poses = GraspApproachingAction().grasp_pose_sequence(
        reference_T_grasp=grasp.grasp_pose,
        end_effector=end_effector,
        grasp_candidate=grasp,
    )

    np.testing.assert_allclose(
        poses.grasp.to_np(),
        end_effector.tool_frame_goal_for_grasp(grasp_pose=grasp.grasp_pose).to_np(),
        atol=1e-9,
    )


def test_reaching_the_grasp_goal_leaves_the_fingers_on_the_grasp(boxed_pr2_world):
    """
    Reaching the returned pose puts the point the fingers meet at on the grasp frame,
    which is what makes them close on the object rather than beside it.
    """
    _, robot, graspable = boxed_pr2_world
    end_effector = robot.left_arm.end_effector
    grasp = grasp_at_origin(graspable)
    poses = GraspApproachingAction().grasp_pose_sequence(
        reference_T_grasp=grasp.grasp_pose,
        end_effector=end_effector,
        grasp_candidate=grasp,
    )

    np.testing.assert_allclose(
        _fingers_at(poses.grasp, end_effector),
        grasp.grasp_pose.position.to_np()[:3].ravel(),
        atol=1e-9,
    )


def test_the_approach_travels_the_distance_it_was_given(boxed_pr2_world):
    """
    The pre-grasp pose is aimed at the same point of the gripper as the grasp, so the
    gripper travels the approach distance rather than that distance plus the offset
    between the tool frame and where the fingers meet.
    """
    _, robot, graspable = boxed_pr2_world
    end_effector = robot.left_arm.end_effector
    grasp = grasp_at_origin(graspable)
    sequence = GraspApproachingAction()

    poses = sequence.grasp_pose_sequence(
        reference_T_grasp=grasp.grasp_pose,
        end_effector=end_effector,
        grasp_candidate=grasp,
    )

    travelled = poses.grasp.to_np()[:3, 3] - poses.pre_grasp.to_np()[:3, 3]
    np.testing.assert_allclose(
        np.linalg.norm(travelled),
        sequence._approach_distance(grasp_candidate=grasp),
        atol=1e-9,
    )
