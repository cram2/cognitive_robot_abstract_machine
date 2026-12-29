"""
Tests of :class:`~coraplex.robot_plans.plan_transformations.GraspAtTheSupport`, which
stops a grasp whose fingers would reach into the surface the object rests on at that
surface and lets only the fingers touch it.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import trimesh

from coraplex.exceptions import GraspTooShallow
from coraplex.plans.executors import PlanExecutor
from coraplex.plans.failures import PlanFailure
from coraplex.robot_plans.actions.core.pick_up import (
    GraspingAction,
    PickUpAction,
    ReachAction,
)
from coraplex.robot_plans.mixins import TouchesTheSupportOfItsGrasp
from coraplex.robot_plans.plan_transformations import (
    GraspAtTheSupport,
    GraspGeometry,
)
from cramph.context import ContextExtension
from cramph.statechart import Statechart
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.collision_checking.collision_matrix import (
    CollisionCheck,
    CollisionRule,
)
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionForEndEffector,
)
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.semantic_annotations import Statue
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from ..conftest import left_or_only_arm
from ...plan_running import robot_extensions, simulated_executor
from .test_plan_transformations import rewritten

TABLE_HEIGHT = 0.75
TABLE_FRONT_EDGE = 0.45
BAR_LENGTH, BAR_WIDTH = 0.06, 0.03
LOW_BAR = 0.01
TALL_BAR = 0.20
DEPTH_TOLERANCE = 1e-4

# %% the scene


@pytest.fixture
def pr2_at_a_table(pr2_world_copy: World) -> tuple[World, PR2, list[ContextExtension]]:
    """
    The PR2 with a table in front of it, and the context extensions of its plans.
    """
    world = pr2_world_copy
    [pr2] = world.get_semantic_annotations_by_type(semantic_annotation_type=PR2)
    BodySpecification.box(
        name="table",
        scale=Scale(x=0.6, y=1.2, z=TABLE_HEIGHT),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            z=TABLE_HEIGHT / 2
        ),
    ).spawn(
        world=world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=TABLE_FRONT_EDGE + 0.3
        ),
    )
    return world, pr2, robot_extensions(pr2)


def table_of(world: World) -> Body:
    return world.get_body_by_name(name="table")


def bar(world: World, *, height: float, floating: float = 0.0) -> Statue:
    """
    :param height: How tall the bar is, in metres.
    :param floating: How far above the table top the bar's underside hangs, in metres.
    :return: A new bar lying in front of the robot, on the table unless `floating`.
    """
    body = BodySpecification.box(
        name="bar",
        scale=Scale(x=BAR_WIDTH, y=BAR_LENGTH, z=height),
        connection_specification=Connection6DoFSpecification(),
    ).spawn(
        world=world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=TABLE_FRONT_EDGE + 0.15, z=TABLE_HEIGHT + floating + height / 2
        ),
    )
    with world.modify_world():
        graspable = Statue(root=body)
        world.add_semantic_annotation(semantic_annotation=graspable)
    world.notify_state_change()
    return graspable


def from_above(
    graspable: Statue, *, height: float, tilt: float = 0.0
) -> GraspCandidate:
    """
    :param tilt: How far the approach leans away from straight down, in radians.
    :return: The grasp coming down onto the middle of the bar's top face.
    """
    return GraspCandidate(
        graspable=graspable,
        grasp_pose=Pose3Dimensional.from_xyz_rpy(
            z=height / 2, pitch=np.pi / 2 - tilt, reference_frame=graspable.root
        ),
    )


def from_the_side(graspable: Statue) -> GraspCandidate:
    """
    :return: The grasp coming at the bar's middle level with the table.
    """
    return GraspCandidate(
        graspable=graspable,
        grasp_pose=Pose3Dimensional.from_xyz_rpy(reference_frame=graspable.root),
    )


def finger_bodies_of(arm: Arm) -> list[Body]:
    return [
        body
        for finger in arm.end_effector.fingers
        for body in finger.bodies_with_collision
    ]


def lowest_finger_point_at_the_grasp(arm: Arm, grasp: GraspCandidate) -> float:
    """
    :return: The height of the lowest point the fingers reach once the tool frame stands
        at `grasp`, while they close from open until they meet the object.
    """
    world = arm._world
    end_effector = arm.end_effector
    tool_goal = end_effector.tool_frame_goal_for_grasp(grasp_pose=grasp.grasp_pose)
    world_T_tool = world.transform(
        spatial_object=tool_goal, target_frame=world.root
    ).to_np()
    width = (
        grasp.width_along_closing_axis if grasp.graspable.root.has_collision() else 0.0
    )
    open_state, closed_state = (
        end_effector.get_joint_state_by_type(state_type=state_type)
        for state_type in (GripperState.OPEN, GripperState.CLOSE)
    )
    lowest = np.inf
    with world.reset_state_context():
        for closing in np.linspace(0.0, 1.0, num=401):
            JointState.from_mapping(
                mapping={
                    connection: open_position
                    + closing
                    * (closed_state.target_value(connection=connection) - open_position)
                    for connection, open_position in open_state.items()
                }
            ).apply_to(world=world)
            lowest = min(lowest, lowest_finger_point_now(arm, world_T_tool))
            if end_effector.fingertips.separation <= width:
                break
    return lowest


def lowest_finger_point_now(arm: Arm, world_T_tool: np.ndarray) -> float:
    """
    :param world_T_tool: Where the tool frame is taken to stand.
    :return: The height of the lowest point of the fingers, with the fingers as they
        stand now.
    """
    lowest = np.inf
    for body in finger_bodies_of(arm):
        vertices = trimesh.transform_points(
            body.collision.combined_mesh.vertices,
            world_T_tool
            @ arm._world.compute_forward_kinematics_np(
                root=arm.end_effector.tool_frame, tip=body
            ),
        )
        lowest = min(lowest, float(vertices[:, 2].min()))
    return lowest


def allows(rules: list[CollisionRule], body_a: Body, body_b: Body) -> bool:
    """
    :return: Whether `rules` take the check between the two bodies out of force.
    """
    world = body_a._world
    check = CollisionCheck.create_and_validate(body_a=body_a, body_b=body_b)
    for rule in rules:
        rule.update(world=world)
        if check in rule.allowed_collision_pairs:
            return True
        if {body_a, body_b} & rule.allowed_collision_bodies:
            return True
    return False


def pick_up_rewritten(
    extensions: list[ContextExtension],
    grasp: GraspCandidate,
    arm: Arm,
    transformation: GraspAtTheSupport,
) -> PickUpAction:
    """
    :return: A pick-up of `grasp`, expanded with `transformation` in place of the one
        every executor adapts plans with.
    """
    pick = PickUpAction(grasp_candidate=grasp, arm=arm)
    rewritten(
        pick,
        extensions,
        [transformation],
        executor_for=lambda context_extensions: simulated_executor(
            context_extensions,
            robot_adaptations=[
                adaptation
                for adaptation in simulated_executor(
                    context_extensions
                ).robot_adaptations
                if not isinstance(adaptation, GraspAtTheSupport)
            ],
        ),
    )
    return pick


def grasp_actions_in(pick: PickUpAction) -> list[TouchesTheSupportOfItsGrasp]:
    """
    :return: The pick-up, its grasp and the grasp's reach.
    """
    return [
        pick,
        *(
            node
            for node in pick.descendants
            if isinstance(node, (GraspingAction, ReachAction))
        ),
    ]


# %% when the grasp is changed


def test_a_grasp_reaching_into_the_support_ends_with_the_fingers_just_above_it(
    pr2_at_a_table,
):
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    low = bar(world, height=LOW_BAR)
    grasp = from_above(low, height=LOW_BAR)
    assert lowest_finger_point_at_the_grasp(arm, grasp) < TABLE_HEIGHT

    pick = pick_up_rewritten(extensions, grasp, arm, GraspAtTheSupport())

    for action in grasp_actions_in(pick):
        assert lowest_finger_point_at_the_grasp(
            arm, action.grasp_candidate
        ) == pytest.approx(TABLE_HEIGHT + 0.0005, abs=DEPTH_TOLERANCE)


@pytest.mark.parametrize("state_type", [GripperState.OPEN, GripperState.CLOSE])
def test_where_a_grasp_stops_does_not_depend_on_how_far_the_gripper_is_open_now(
    pr2_at_a_table, state_type: GripperState
):
    """
    A pick-up opens the gripper on its way and closes it at the grasp, which moves the
    fingertips of a gripper with rotating jaws further out.
    """
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    low = bar(world, height=LOW_BAR)
    arm.end_effector.get_joint_state_by_type(state_type=state_type).apply_to(
        world=world
    )

    pick = pick_up_rewritten(
        extensions, from_above(low, height=LOW_BAR), arm, GraspAtTheSupport()
    )

    assert lowest_finger_point_at_the_grasp(arm, pick.grasp_candidate) == pytest.approx(
        TABLE_HEIGHT + 0.0005, abs=DEPTH_TOLERANCE
    )


def test_reading_how_low_the_fingers_reach_does_not_move_the_gripper_in_the_world(
    pr2_at_a_table,
):
    """
    Whoever listens to the world, such as another process, would be told of a state the
    gripper is not in.
    """
    world, pr2, _ = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    low = bar(world, height=LOW_BAR)
    geometry = GraspGeometry(
        grasp_candidate=from_above(low, height=LOW_BAR), gripper=arm.end_effector
    )
    # the gripper reads the point its fingers meet at once, by moving them
    assert geometry.world_T_tool.shape == (4, 4)
    version_before = world.state.version

    assert geometry.lowest_finger_height < TABLE_HEIGHT

    assert world.state.version == version_before


@pytest.mark.parametrize("perception_error", [-0.008, -0.003, 0.003])
def test_the_fingers_stop_at_the_support_however_high_the_object_was_perceived(
    pr2_at_a_table, perception_error: float
):
    """
    A perceived object may be sunk into what it rests on, or hover above it.
    """
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    low = bar(world, height=LOW_BAR, floating=perception_error)

    pick = pick_up_rewritten(
        extensions, from_above(low, height=LOW_BAR), arm, GraspAtTheSupport()
    )

    assert lowest_finger_point_at_the_grasp(arm, pick.grasp_candidate) == pytest.approx(
        TABLE_HEIGHT + 0.0005, abs=DEPTH_TOLERANCE
    )
    assert pick.support_the_fingers_touch is table_of(world)


def test_the_table_a_robot_is_bolted_onto_is_a_support_its_fingers_stop_at(
    tracy_world_copy: World,
):
    world = tracy_world_copy
    [tracy] = world.get_semantic_annotations_by_type(semantic_annotation_type=Tracy)
    arm = left_or_only_arm(tracy)
    table = world.get_body_by_name(name="table")
    assert table in world.robot_bodies_with_collision
    body = BodySpecification.box(
        name="bar",
        scale=Scale(x=BAR_WIDTH, y=BAR_LENGTH, z=LOW_BAR),
        connection_specification=Connection6DoFSpecification(),
    ).spawn(
        world=world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.8, y=0.3, z=tracy.table.top_z + LOW_BAR / 2
        ),
    )
    with world.modify_world():
        low = Statue(root=body)
        world.add_semantic_annotation(semantic_annotation=low)
    world.notify_state_change()
    grasp = from_above(low, height=LOW_BAR)
    assert lowest_finger_point_at_the_grasp(arm, grasp) < tracy.table.top_z

    pick = pick_up_rewritten(robot_extensions(tracy), grasp, arm, GraspAtTheSupport())

    assert pick.support_the_fingers_touch is table
    assert lowest_finger_point_at_the_grasp(arm, pick.grasp_candidate) == pytest.approx(
        tracy.table.top_z + 0.0005, abs=DEPTH_TOLERANCE
    )


def test_a_grasp_raised_to_the_support_still_comes_straight_down(pr2_at_a_table):
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    low = bar(world, height=LOW_BAR)
    grasp = from_above(low, height=LOW_BAR)

    pick = pick_up_rewritten(extensions, grasp, arm, GraspAtTheSupport())

    raised = pick.grasp_candidate.grasp_pose.to_np()
    planned = grasp.grasp_pose.to_np()
    assert raised[:3, :3] == pytest.approx(planned[:3, :3])
    assert raised[:2, 3] == pytest.approx(planned[:2, 3])
    assert raised[2, 3] > planned[2, 3]


def test_the_fingertip_clearance_sets_how_far_above_the_support_the_fingers_stop(
    pr2_at_a_table,
):
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    low = bar(world, height=LOW_BAR)

    pick = pick_up_rewritten(
        extensions,
        from_above(low, height=LOW_BAR),
        arm,
        GraspAtTheSupport(fingertip_clearance=0.003),
    )

    assert lowest_finger_point_at_the_grasp(arm, pick.grasp_candidate) == pytest.approx(
        TABLE_HEIGHT + 0.003, abs=DEPTH_TOLERANCE
    )


def test_a_slanted_approach_within_the_limit_is_raised_along_itself(pr2_at_a_table):
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    low = bar(world, height=LOW_BAR)
    grasp = from_above(low, height=LOW_BAR, tilt=np.radians(20))

    pick = pick_up_rewritten(extensions, grasp, arm, GraspAtTheSupport())

    assert lowest_finger_point_at_the_grasp(arm, pick.grasp_candidate) == pytest.approx(
        TABLE_HEIGHT + 0.0005, abs=DEPTH_TOLERANCE
    )
    raised = pick.grasp_candidate.grasp_pose.to_np()
    planned = grasp.grasp_pose.to_np()
    approach = planned[:3, 0]
    moved = raised[:3, 3] - planned[:3, 3]
    assert np.cross(moved, approach) == pytest.approx(np.zeros(3), abs=1e-9)
    assert np.dot(moved, approach) < 0


def test_an_object_whose_root_has_no_collision_is_grasped_at_its_support(
    pr2_at_a_table,
):
    """
    An object may carry its geometry in the bodies below its root.
    """
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    middle_height = TABLE_HEIGHT + LOW_BAR / 2
    frame = BodySpecification(
        name="bar_frame", connection_specification=Connection6DoFSpecification()
    ).spawn(
        world=world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=TABLE_FRONT_EDGE + 0.15, z=middle_height
        ),
    )
    shape = BodySpecification.box(
        name="bar_shape", scale=Scale(x=BAR_WIDTH, y=BAR_LENGTH, z=LOW_BAR)
    ).spawn(world=world, parent=frame)
    with world.modify_world():
        low = Statue(root=frame)
        world.add_semantic_annotation(semantic_annotation=low)
    world.notify_state_change()
    assert not low.root.has_collision()
    assert shape in low.bodies_with_collision

    pick = pick_up_rewritten(
        extensions, from_above(low, height=LOW_BAR), arm, GraspAtTheSupport()
    )

    assert pick.support_the_fingers_touch is table_of(world)
    assert lowest_finger_point_at_the_grasp(arm, pick.grasp_candidate) == pytest.approx(
        TABLE_HEIGHT + 0.0005, abs=DEPTH_TOLERANCE
    )


# %% when the grasp is left alone


def test_a_grasp_whose_fingers_stay_above_the_support_is_unchanged(pr2_at_a_table):
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    tall = bar(world, height=TALL_BAR)
    grasp = from_above(tall, height=TALL_BAR)
    assert lowest_finger_point_at_the_grasp(arm, grasp) > TABLE_HEIGHT

    pick = pick_up_rewritten(extensions, grasp, arm, GraspAtTheSupport())

    assert pick.grasp_candidate is grasp
    assert all(
        isinstance(rule, AllowCollisionForEndEffector)
        for rule in pick.temporary_collision_rules
    )


def test_an_approach_slanted_past_the_limit_is_unchanged(pr2_at_a_table):
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    low = bar(world, height=LOW_BAR)
    grasp = from_above(low, height=LOW_BAR, tilt=np.radians(20))

    pick = pick_up_rewritten(
        extensions, grasp, arm, GraspAtTheSupport(max_approach_angle=np.radians(10))
    )

    assert pick.grasp_candidate is grasp


def test_a_grasp_from_the_side_is_unchanged(pr2_at_a_table):
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    grasp = from_the_side(bar(world, height=LOW_BAR))

    pick = pick_up_rewritten(extensions, grasp, arm, GraspAtTheSupport())

    assert pick.grasp_candidate is grasp


def test_a_grasp_of_an_object_resting_on_nothing_is_unchanged(pr2_at_a_table):
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    floating = bar(world, height=LOW_BAR, floating=0.01)
    grasp = from_above(floating, height=LOW_BAR)
    assert lowest_finger_point_at_the_grasp(arm, grasp) < TABLE_HEIGHT

    pick = pick_up_rewritten(extensions, grasp, arm, GraspAtTheSupport())

    assert pick.grasp_candidate is grasp


# %% how little of the object may be held


def test_a_grasp_too_shallow_is_a_failure_a_plan_can_recover_from():
    """
    Another grasp of the object may hold more of it.
    """
    assert issubclass(GraspTooShallow, PlanFailure)


def test_a_grasp_holding_little_of_the_object_is_still_tried(pr2_at_a_table):
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    low = bar(world, height=0.005)

    pick = pick_up_rewritten(
        extensions, from_above(low, height=0.005), arm, GraspAtTheSupport()
    )

    assert lowest_finger_point_at_the_grasp(arm, pick.grasp_candidate) == pytest.approx(
        TABLE_HEIGHT + 0.0005, abs=DEPTH_TOLERANCE
    )


def test_a_grasp_holding_less_than_the_minimum_grip_depth_fails_before_moving(
    pr2_at_a_table,
):
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    low = bar(world, height=0.005)

    with pytest.raises(GraspTooShallow):
        pick_up_rewritten(
            extensions,
            from_above(low, height=0.005),
            arm,
            GraspAtTheSupport(minimum_grip_depth=0.02),
        )


def test_a_grasp_holding_at_least_the_minimum_grip_depth_is_raised(pr2_at_a_table):
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    low = bar(world, height=0.02)

    pick = pick_up_rewritten(
        extensions,
        from_above(low, height=0.02),
        arm,
        GraspAtTheSupport(minimum_grip_depth=0.01),
    )

    assert lowest_finger_point_at_the_grasp(arm, pick.grasp_candidate) == pytest.approx(
        TABLE_HEIGHT + 0.0005, abs=DEPTH_TOLERANCE
    )


# %% what the hand may touch


def test_only_the_fingers_may_touch_the_support_during_a_grasp_at_it(pr2_at_a_table):
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    low = bar(world, height=LOW_BAR)
    table = table_of(world)
    fingers = finger_bodies_of(arm)
    rest_of_the_hand = [
        body for body in arm.end_effector.bodies_with_collision if body not in fingers
    ]
    assert rest_of_the_hand

    pick = pick_up_rewritten(
        extensions, from_above(low, height=LOW_BAR), arm, GraspAtTheSupport()
    )

    for action in grasp_actions_in(pick):
        rules = action.temporary_collision_rules
        assert not any(isinstance(rule, AllowCollisionForEndEffector) for rule in rules)
        assert all(allows(rules, finger, table) for finger in fingers)
        assert not any(allows(rules, body, table) for body in rest_of_the_hand)


def test_the_hand_may_touch_the_object_and_the_object_its_support(pr2_at_a_table):
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    low = bar(world, height=LOW_BAR)

    pick = pick_up_rewritten(
        extensions, from_above(low, height=LOW_BAR), arm, GraspAtTheSupport()
    )

    rules = pick.temporary_collision_rules
    assert all(
        allows(rules, body, low.root) for body in arm.end_effector.bodies_with_collision
    )
    assert allows(rules, low.root, table_of(world))


def test_the_hand_may_touch_what_stands_around_the_object_during_a_grasp_at_its_support(
    pr2_at_a_table,
):
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    low = bar(world, height=LOW_BAR)
    wall = BodySpecification.box(
        name="wall_next_to_the_bar",
        scale=Scale(x=0.3, y=0.01, z=0.1),
    ).spawn(
        world=world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=TABLE_FRONT_EDGE + 0.15, y=BAR_LENGTH, z=TABLE_HEIGHT + 0.05
        ),
    )

    pick = pick_up_rewritten(
        extensions, from_above(low, height=LOW_BAR), arm, GraspAtTheSupport()
    )

    for action in grasp_actions_in(pick):
        rules = action.temporary_collision_rules
        assert all(
            allows(rules, body, wall) for body in arm.end_effector.bodies_with_collision
        )
        assert allows(rules, low.root, wall)


def test_the_fingers_may_touch_each_other_during_a_grasp_at_the_support(
    pr2_at_a_table,
):
    """
    Closing on a thin object brings the fingers close together, so keeping them apart
    would push them off the object.
    """
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    low = bar(world, height=LOW_BAR)
    finger_a, finger_b = arm.end_effector.fingers

    pick = pick_up_rewritten(
        extensions, from_above(low, height=LOW_BAR), arm, GraspAtTheSupport()
    )

    for action in grasp_actions_in(pick):
        assert all(
            allows(action.temporary_collision_rules, body_a, body_b)
            for body_a in finger_a.bodies_with_collision
            for body_b in finger_b.bodies_with_collision
        )


def test_the_hand_may_touch_a_body_that_joined_the_world_after_the_plan_was_expanded(
    pr2_at_a_table,
):
    """
    What the hand may touch follows the world model, which changes while a plan runs.
    """
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    low = bar(world, height=LOW_BAR)
    pick = pick_up_rewritten(
        extensions, from_above(low, height=LOW_BAR), arm, GraspAtTheSupport()
    )

    late = BodySpecification.box(
        name="late_arrival", scale=Scale(x=0.05, y=0.05, z=0.05)
    ).spawn(
        world=world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=TABLE_FRONT_EDGE + 0.15, y=0.2, z=TABLE_HEIGHT + 0.025
        ),
    )

    rules = pick.temporary_collision_rules
    assert all(
        allows(rules, body, late) for body in arm.end_effector.bodies_with_collision
    )
    assert allows(rules, low.root, late)


def test_what_the_hand_may_touch_arrives_with_an_action_sent_to_another_process(
    pr2_at_a_table,
):
    """
    A receiver does not expand an action again.
    """
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    low = bar(world, height=LOW_BAR)
    pick = pick_up_rewritten(
        extensions, from_above(low, height=LOW_BAR), arm, GraspAtTheSupport()
    )

    received = Statechart.from_json(
        data=json.loads(json.dumps(pick.statechart.to_json())),
        context=simulated_executor(extensions).context,
        **WorldEntityWithIDKwargsTracker.from_world(world=world).create_kwargs(),
    )

    [rule] = received.get_node_by_index(index=pick.index).temporary_collision_rules
    assert rule == pick.temporary_collision_rules[0]
    assert rule.support is table_of(world)


def test_the_whole_hand_may_touch_a_support_enclosing_the_object(pr2_at_a_table):
    world, pr2, extensions = pr2_at_a_table
    arm = left_or_only_arm(pr2)
    bottom_thickness, wall_height = 0.01, 0.1
    bottom = TABLE_HEIGHT + bottom_thickness

    def plate(*, x: float, y: float, z: float, scale: Scale) -> Box:
        return Box(
            scale=scale,
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=x, y=y, z=z
            ),
        )

    drawer = BodySpecification(
        name="drawer",
        shapes=ShapeCollection(
            shapes=[
                plate(x=0, y=0, z=0, scale=Scale(x=0.3, y=0.3, z=bottom_thickness)),
                plate(
                    x=0,
                    y=0.15,
                    z=wall_height / 2,
                    scale=Scale(x=0.3, y=0.01, z=wall_height),
                ),
                plate(
                    x=0,
                    y=-0.15,
                    z=wall_height / 2,
                    scale=Scale(x=0.3, y=0.01, z=wall_height),
                ),
            ]
        ),
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=TABLE_FRONT_EDGE + 0.15, z=TABLE_HEIGHT + bottom_thickness / 2
        ),
    ).spawn(world=world)
    low = bar(world, height=LOW_BAR, floating=bottom_thickness)
    fingers = finger_bodies_of(arm)
    rest_of_the_hand = [
        body for body in arm.end_effector.bodies_with_collision if body not in fingers
    ]

    pick = pick_up_rewritten(
        extensions, from_above(low, height=LOW_BAR), arm, GraspAtTheSupport()
    )

    assert lowest_finger_point_at_the_grasp(arm, pick.grasp_candidate) == pytest.approx(
        bottom + 0.0005, abs=DEPTH_TOLERANCE
    )
    for action in grasp_actions_in(pick):
        assert action.support_the_fingers_touch is None
        rules = action.temporary_collision_rules
        assert all(allows(rules, body, drawer) for body in rest_of_the_hand)


# %% where it runs


def test_every_executor_grasps_at_the_support(pr2_at_a_table):
    world, pr2, extensions = pr2_at_a_table

    executor: PlanExecutor = simulated_executor(extensions)

    assert any(
        isinstance(adaptation, GraspAtTheSupport) for adaptation in executor.adaptations
    )
