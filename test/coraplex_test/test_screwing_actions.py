"""
Tests for joint-driven screwing actions in
:mod:`coraplex.robot_plans.actions.core.screwing`.
"""

from __future__ import annotations

import math
from datetime import timedelta

import numpy as np
import pytest

from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.core.exceptions import (
    MissingHelicalScrewConnection,
    NegativeScrewTurns,
    NonToolGraspForScrewing,
)
from coraplex.robot_plans.actions.core.pick_up import GraspingAction, PickUpAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from coraplex.robot_plans.actions.core.screwing import (
    InsertScrewAction,
    ScrewByHandAction,
    ScrewJointAction,
    ScrewThreadAction,
    ScrewWithToolAction,
)
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.executor import NoPacing
from cramph.statechart import Statechart
from giskardpy.motion_statechart.tasks.cartesian_tasks import HoldPose
from giskardpy.motion_statechart.tasks.grasped_mechanism import (
    ArticulateGraspedMechanism,
)
from giskardpy.motion_statechart.tasks.gripper import MoveFingers
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionForEndEffector,
)
from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import DoesNotBelongToAWorldError
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bolt,
    BoltHead,
    Screwdriver,
)
from semantic_digital_twin.specifications.connections import (
    ScrewAxisConnectionSpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.geometry import Box, Cylinder, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from ..plan_running import simulated_executor, statechart_of

# %% world builders


def _build_tracy_world() -> tuple[World, Tracy]:
    """
    Create a simulation world containing Tracy with both arms parked.

    :return: The world and Tracy robot annotation.
    """
    world = URDFParser.from_file(file_path=Tracy.get_ros_file_path()).create_world()
    tracy = Tracy.from_world(world=world)
    for arm in tracy.all_arms:
        arm.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
            world=world
        )
    return world, tracy


def _add_fixed_box(
    *,
    world: World,
    name: str,
    position: tuple[float, float, float],
    scale: Scale,
) -> Body:
    """
    Add a fixed box body to ``world`` at ``position``.

    :param world: World to add the box to.
    :param name: Name of the spawned body.
    :param position: World ``(x, y, z)`` position in metres.
    :param scale: Box dimensions.
    :return: The spawned body.
    """
    shapes = ShapeCollection(shapes=[Box(scale=scale)])
    body = Body(name=PrefixedName(name=name), collision=shapes, visual=shapes)
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        world.add_connection(
            connection=FixedConnection(
                parent=world.root,
                child=body,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=position[0], y=position[1], z=position[2]
                ),
            )
        )
    return body


def _add_threaded_bolt(
    *,
    world: World,
    parent: Body,
    name: str = "bolt",
    position: tuple[float, float, float] = (0.022, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    screw_pitch: float = 0.002,
    turns: float = 1.0,
    axis: Vector3Dimensional | None = None,
    annotate_bolt: bool = True,
    head_offset: float | None = None,
) -> tuple[Body, ScrewAxisConnection]:
    """
    Spawn a procedural box bolt connected to ``parent`` by a helical
    :class:`ScrewAxisConnection`.

    :param world: World to spawn the bolt into.
    :param parent: Parent body the bolt threads into.
    :param name: Body name.
    :param position:``(x, y, z)`` offset in ``parent``'s frame.
    :param rotation:``(yaw, pitch, roll)`` orientation in ``parent``'s frame.
    :param screw_pitch: Thread pitch in metres per revolution.
    :param turns: Revolutions defining the joint's lower limit.
    :param axis: Thread axis; defaults to +X.
    :param annotate_bolt: Whether to add a :class:`Bolt` semantic annotation.
    :param head_offset: Optional +X offset in metres for a child :class:`BoltHead`.
    :return: The bolt body and its screw axis connection.
    """
    thread_axis = Vector3Dimensional.X() if axis is None else axis
    shapes = ShapeCollection(shapes=[Box(scale=Scale(x=0.05, y=0.015, z=0.015))])
    body = Body(name=PrefixedName(name=name), collision=shapes, visual=shapes)
    if screw_pitch < 0.0:
        lower_position = 0.0
        upper_position = 2.0 * math.pi * turns
    else:
        lower_position = -2.0 * math.pi * turns
        upper_position = 0.0
    degree_of_freedom_limits = DegreeOfFreedomLimits.from_position_range_and_speed(
        lower_position=lower_position,
        upper_position=upper_position,
        maximum_speed=1.0,
    )
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        connection = ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_helical_screw_axis(
                axis=thread_axis, pitch=screw_pitch
            ),
            dof_limits=degree_of_freedom_limits,
        ).connect(
            world=world,
            child=body,
            parent=parent,
            parent_T_connection=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=position[0],
                y=position[1],
                z=position[2],
                yaw=rotation[0],
                pitch=rotation[1],
                roll=rotation[2],
            ),
        )
        if annotate_bolt:
            bolt = Bolt(root=body)
            world.add_semantic_annotation(semantic_annotation=bolt)
            if head_offset is not None:
                head_body = Body(name=PrefixedName(name=f"{name}_head"))
                world.add_kinematic_structure_entity(
                    kinematic_structure_entity=head_body
                )
                world.add_connection(
                    connection=FixedConnection(
                        parent=body,
                        child=head_body,
                        parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                            x=head_offset, reference_frame=body
                        ),
                    )
                )
                head = BoltHead(root=head_body)
                world.add_semantic_annotation(semantic_annotation=head)
                bolt.add(part=head)
    return body, connection


def _bolt_annotation(*, world: World, body: Body) -> Bolt:
    """
    Find the :class:`Bolt` semantic annotation attached to ``body`` in ``world``.

    :param world: World holding the semantic annotation.
    :param body: Bolt root body to look up.
    :return: Matching :class:`Bolt` annotation.
    """
    return next(
        bolt
        for bolt in world.get_semantic_annotations_by_type(
            semantic_annotation_type=Bolt
        )
        if bolt.root is body
    )


def _add_screwdriver(
    *,
    world: World,
    position: tuple[float, float, float],
    length: float = 0.10,
    diameter: float = 0.03,
) -> Screwdriver:
    """
    Spawn a procedural screwdriver with a dedicated tip body in ``world``.

    :param world: World to spawn the screwdriver into.
    :param position: Starting ``(x, y, z)`` position in world coordinates.
    :param length: Screwdriver length in metres.
    :param diameter: Screwdriver handle diameter in metres.
    :return: The spawned :class:`Screwdriver` semantic annotation.
    """
    shapes = ShapeCollection(shapes=[Cylinder(width=diameter, height=length)])
    handle = Body(
        name=PrefixedName(name="screwdriver"), collision=shapes, visual=shapes
    )
    tip = Body(name=PrefixedName(name="screwdriver_end_effector"))
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=handle)
        world.add_connection(
            connection=Connection6DoF.create_with_dofs(
                world=world,
                parent=world.root,
                child=handle,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=position[0], y=position[1], z=position[2]
                ),
            )
        )
        world.add_kinematic_structure_entity(kinematic_structure_entity=tip)
        world.add_connection(
            connection=FixedConnection(
                parent=handle,
                child=tip,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=-length / 2.0,
                    pitch=math.pi,
                    reference_frame=handle,
                ),
            )
        )
        screwdriver = Screwdriver(root=handle, grasp_height=length / 4.0)
        world.add_semantic_annotation(semantic_annotation=screwdriver)
    return screwdriver


# %% action structure and error handling


def test_screw_joint_action_goal_position_handles_turns_travel_and_clamping() -> None:
    """
    Verify :attr:`ScrewJointAction.goal_position` computes angles from turns or travel
    distance and clamps against both joint limits.
    """
    world, robot = _build_tracy_world()
    arm = robot.right_arm
    plate = _add_fixed_box(
        world=world,
        name="plate",
        position=(0.5, 0.0, 1.0),
        scale=Scale(x=0.05, y=0.05, z=0.05),
    )
    bolt, _ = _add_threaded_bolt(
        world=world, parent=plate, screw_pitch=0.002, turns=1.0
    )

    assert ScrewJointAction.from_turns(
        arm=arm, screw_body=bolt, turns=0.5
    ).goal_position == pytest.approx(-math.pi)
    assert ScrewJointAction(
        arm=arm, screw_body=bolt, travel_distance=-0.0005
    ).goal_position == pytest.approx(-math.pi / 2.0)
    assert ScrewJointAction.from_turns(
        arm=arm, screw_body=bolt, turns=5.0
    ).goal_position == pytest.approx(-2.0 * math.pi)
    assert ScrewJointAction(
        arm=arm, screw_body=bolt, travel_distance=0.005
    ).goal_position == pytest.approx(0.0)


def test_screw_joint_action_goal_position_clamps_left_handed_thread() -> None:
    """
    Verify :attr:`ScrewJointAction.goal_position` handles a negative thread pitch and
    clamps against both positive and zero limits.
    """
    world, robot = _build_tracy_world()
    arm = robot.right_arm
    plate = _add_fixed_box(
        world=world,
        name="plate",
        position=(0.5, 0.0, 1.0),
        scale=Scale(x=0.05, y=0.05, z=0.05),
    )
    bolt, _ = _add_threaded_bolt(
        world=world, parent=plate, screw_pitch=-0.002, turns=1.0
    )

    assert ScrewJointAction.from_turns(
        arm=arm, screw_body=bolt, turns=0.5
    ).goal_position == pytest.approx(math.pi)
    assert ScrewJointAction.from_turns(
        arm=arm, screw_body=bolt, turns=5.0
    ).goal_position == pytest.approx(2.0 * math.pi)
    assert ScrewJointAction(
        arm=arm, screw_body=bolt, travel_distance=0.005
    ).goal_position == pytest.approx(0.0)


def test_screw_joint_action_goal_position_error_cases() -> None:
    """
    Verify :class:`ScrewJointAction` raises custom exceptions for invalid inputs.
    """
    world, robot = _build_tracy_world()
    arm = robot.right_arm
    plate = _add_fixed_box(
        world=world,
        name="plate",
        position=(0.5, 0.0, 1.0),
        scale=Scale(x=0.05, y=0.05, z=0.05),
    )
    bolt, _ = _add_threaded_bolt(world=world, parent=plate)

    hinged = Body(name=PrefixedName(name="hinged"))
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=hinged)
        ScrewAxisConnectionSpecification(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            )
        ).connect(world=world, child=hinged, parent=plate)

    with pytest.raises(MissingHelicalScrewConnection):
        _ = ScrewJointAction(
            arm=arm, screw_body=hinged, travel_distance=-0.002
        ).goal_position

    with pytest.raises(MissingHelicalScrewConnection):
        _ = ScrewJointAction.from_turns(arm=arm, screw_body=hinged, turns=1.0)

    with pytest.raises(NegativeScrewTurns):
        _ = ScrewJointAction.from_turns(arm=arm, screw_body=bolt, turns=-0.25)


def test_screw_joint_action_error_collision_rules_and_goal() -> None:
    """
    Verify :class:`ScrewJointAction` checks parent connections, collision rules, and
    goal.
    """
    world, robot = _build_tracy_world()
    arm = robot.right_arm
    fixed_plate = _add_fixed_box(
        world=world,
        name="plate",
        position=(2.4, 2.2, 1.0),
        scale=Scale(x=0.05, y=0.05, z=0.05),
    )

    assert "allow_gripper_collision" not in ScrewJointAction.__annotations__
    assert "allow_gripper_collision" not in ScrewThreadAction.__annotations__
    assert "approach_clearance" not in ScrewThreadAction.__annotations__

    detached = Body(name=PrefixedName(name="detached"))
    with pytest.raises(DoesNotBelongToAWorldError):
        _ = ScrewJointAction(
            arm=arm, screw_body=detached, travel_distance=-0.002
        ).goal_position

    with pytest.raises(DoesNotBelongToAWorldError):
        _ = ScrewJointAction.from_turns(arm=arm, screw_body=detached, turns=1.0)

    missing = ScrewJointAction(arm=arm, screw_body=fixed_plate, travel_distance=-0.002)
    with pytest.raises(MissingHelicalScrewConnection):
        _ = missing.goal_position

    with pytest.raises(MissingHelicalScrewConnection):
        _ = ScrewJointAction.from_turns(arm=arm, screw_body=fixed_plate, turns=1.0)

    bolt, _ = _add_threaded_bolt(world=world, parent=fixed_plate)
    default_action = ScrewJointAction.from_turns(arm=arm, screw_body=bolt, turns=1.0)
    assert default_action.allow_gripper_collision is False
    assert default_action.create_temporary_collision_rules() == []

    action = ScrewJointAction.from_turns(
        arm=arm, screw_body=bolt, turns=0.5, allow_gripper_collision=True
    )
    [rule] = action.create_temporary_collision_rules()
    assert isinstance(rule, AllowCollisionForEndEffector)
    assert rule.end_effector is arm.end_effector

    goal = action.create_goal()
    assert isinstance(goal, ArticulateGraspedMechanism)
    assert goal.tip_link is arm.end_effector.tool_frame
    assert goal.environment_link is bolt
    assert goal.goal_position == pytest.approx(-math.pi)


def test_screw_by_hand_and_with_tool_actions_use_bolt_head_grasp_and_build_steps() -> (
    None
):
    """
    Verify :class:`ScrewByHandAction` and :class:`ScrewWithToolAction` use
    :class:`BoltHead` grasp candidates, validate held tools, and build separate step
    sequences.
    """
    world, robot = _build_tracy_world()
    extensions = [RobotAccess(robot=robot)]
    arm = robot.right_arm
    plate = _add_fixed_box(
        world=world,
        name="plate",
        position=(2.4, 2.2, 1.0),
        scale=Scale(x=0.05, y=0.05, z=0.05),
    )
    bolt_body, _ = _add_threaded_bolt(
        world=world, parent=plate, annotate_bolt=True, head_offset=0.025
    )
    bolt_annotation = _bolt_annotation(world=world, body=bolt_body)
    head_grasp = bolt_annotation.grasp_candidates()[0]
    assert isinstance(head_grasp.graspable, BoltHead)

    hand_action = ScrewByHandAction(
        arm=arm,
        grasp_candidate=head_grasp,
        turns=0.5,
        allow_gripper_collision=True,
    )
    assert (
        ScrewByHandAction(arm=arm, grasp_candidate=head_grasp).allow_gripper_collision
        is False
    )

    invalid_tool_action = ScrewWithToolAction(
        arm=arm,
        grasp_candidate=head_grasp,
        tool_grasp=head_grasp,
    )
    with pytest.raises(NonToolGraspForScrewing):
        _ = invalid_tool_action.tool_tip_T_tool_frame

    statechart_of(simulated_executor(extensions), hand_action)
    assert any(isinstance(node, GraspingAction) for node in hand_action.nodes)
    joint_actions = [
        node for node in hand_action.nodes if isinstance(node, ScrewJointAction)
    ]
    assert len(joint_actions) == 1
    assert joint_actions[0].screw_body is bolt_annotation.head.root
    assert joint_actions[0].goal_position == pytest.approx(-math.pi)
    assert joint_actions[0].allow_gripper_collision is True
    assert any(
        isinstance(node, MoveFingers)
        for step in hand_action.nodes
        for node in [step, *step.descendants]
    )

    screwdriver = _add_screwdriver(world=world, position=(2.2, 2.2, 1.0))
    tool_action = ScrewWithToolAction(
        arm=arm,
        grasp_candidate=head_grasp,
        tool_grasp=screwdriver.grasp_candidates()[0],
        turns=0.5,
        allow_gripper_collision=True,
    )
    tip_T_tool_frame = tool_action.tool_tip_T_tool_frame.to_coordinate_change()
    tool_frame_goal = tool_action.tool_frame_goal_for_tip(
        grasp_pose=head_grasp.grasp_pose
    )
    tip_in_head = (
        tool_frame_goal.to_coordinate_change() @ tip_T_tool_frame.inverse()
    ).to_np()
    grasp_matrix = head_grasp.grasp_pose.to_np()
    np.testing.assert_allclose(tip_in_head[:3, 3], grasp_matrix[:3, 3], atol=1e-9)
    np.testing.assert_allclose(tip_in_head[:3, 2], grasp_matrix[:3, 0], atol=1e-9)

    statechart_of(simulated_executor(extensions), tool_action)
    assert not any(isinstance(node, GraspingAction) for node in tool_action.nodes)
    assert not any(
        isinstance(node, MoveFingers)
        for step in tool_action.nodes
        for node in [step, *step.descendants]
    )
    tool_joint_actions = [
        node for node in tool_action.nodes if isinstance(node, ScrewJointAction)
    ]
    assert len(tool_joint_actions) == 1
    assert tool_joint_actions[0].allow_gripper_collision is True


def test_insert_screw_action_steps_respect_turn_by_hand_flag() -> None:
    """
    Verify :class:`InsertScrewAction` toggles the hand-turn step and allows gripper
    collision.
    """
    world, robot = _build_tracy_world()
    extensions = [RobotAccess(robot=robot)]
    arm = robot.right_arm
    plate = _add_fixed_box(
        world=world,
        name="plate",
        position=(2.4, 2.2, 1.0),
        scale=Scale(x=0.05, y=0.05, z=0.05),
    )
    bolt_body, _ = _add_threaded_bolt(world=world, parent=plate)
    bolt = _bolt_annotation(world=world, body=bolt_body)
    target = Pose3Dimensional.from_xyz_rpy(x=0.02, reference_frame=plate)

    with_turn = InsertScrewAction(
        arm=arm,
        graspable=bolt,
        counterpart=plate,
        goal_pose=target,
        turn_by_hand=True,
    )
    executor = simulated_executor(extensions)
    executor.compile(statechart=statechart_of(executor, with_turn))
    assert any(isinstance(node, ScrewJointAction) for node in with_turn.nodes)
    assert any(
        isinstance(node, HoldPose)
        for step in with_turn.nodes
        for node in [step, *step.descendants]
    )
    assert bolt.root in with_turn.compute_world_access().read_frames
    [rule] = with_turn.create_temporary_collision_rules()
    assert isinstance(rule, AllowCollisionForEndEffector)
    assert rule.end_effector is arm.end_effector

    without_turn = InsertScrewAction(
        arm=arm,
        graspable=bolt,
        counterpart=plate,
        goal_pose=target,
        turn_by_hand=False,
    )
    statechart_of(simulated_executor(extensions), without_turn)
    assert not any(isinstance(node, ScrewJointAction) for node in without_turn.nodes)


# %% kinematic execution


def test_screw_by_hand_action_drives_screw_connection_kinematically() -> None:
    """
    Verify :class:`ScrewByHandAction` drives a threaded bolt to the expected joint
    angle.
    """
    world, tracy = _build_tracy_world()
    plate = _add_fixed_box(
        world=world,
        name="nut_plate",
        position=(0.528, 0.0, 1.0),
        scale=Scale(x=0.04, y=0.04, z=0.04),
    )
    bolt, connection = _add_threaded_bolt(
        world=world,
        parent=plate,
        position=(0.022, 0.0, 0.0),
        turns=0.5,
        annotate_bolt=True,
        head_offset=0.030,
    )
    bolt_annotation = _bolt_annotation(world=world, body=bolt)

    context = StatechartContext.with_extensions(
        world=world, extensions=[RobotAccess(robot=tracy)]
    )
    statechart = Statechart(context=context)
    statechart.add_node(
        node=Sequence(
            nodes=[
                ParkArmsAction(arms=tracy.all_arms),
                ScrewByHandAction(
                    arm=tracy.right_arm,
                    grasp_candidate=bolt_annotation.grasp_candidates()[3],
                    turns=0.5,
                    allow_gripper_collision=True,
                ),
                ParkArmsAction(arms=tracy.all_arms),
            ]
        )
    )

    executor = KinematicallySimulatedPlanExecutor(
        context=context,
        simulation_time_per_action=timedelta(minutes=5),
        pacer=NoPacing(),
    )
    try:
        executor.compile(statechart=statechart)
        executor.execute()
    finally:
        executor.close()

    assert connection.position == pytest.approx(-math.pi, abs=1e-2)


def test_pick_insert_and_tighten_bolt_with_screwdriver_kinematically() -> None:
    """
    Verify picking, inserting, and driving a bolt with a :class:`Screwdriver` reattaches
    the bolt and drives its screw joint to completion.
    """
    world, tracy = _build_tracy_world()
    plate = _add_fixed_box(
        world=world,
        name="target_plate",
        position=(0.55, 0.0, 0.88),
        scale=Scale(x=0.08, y=0.08, z=0.04),
    )
    holder = _add_fixed_box(
        world=world,
        name="bolt_holder",
        position=(0.55, -0.25, 0.88),
        scale=Scale(x=0.06, y=0.06, z=0.04),
    )
    bolt, _ = _add_threaded_bolt(
        world=world,
        parent=holder,
        position=(-0.025, 0.0, 0.025),
        rotation=(0.0, -math.pi / 2.0, 0.0),
        turns=0.5,
    )
    screwdriver = _add_screwdriver(
        world=world, position=(0.575, -0.25, 0.88 + 0.025 + 0.05)
    )
    bolt_annotation = _bolt_annotation(world=world, body=bolt)
    bolt_grasp = bolt_annotation.grasp_candidates()[0]
    screwdriver_grasp = screwdriver.grasp_candidates()[0]
    target_location = Pose3Dimensional.from_xyz_rpy(
        x=0.0, y=-0.032, z=0.06, pitch=-math.pi / 2.0, reference_frame=plate
    )

    context = StatechartContext.with_extensions(
        world=world, extensions=[RobotAccess(robot=tracy)]
    )
    statechart = Statechart(context=context)
    statechart.add_node(
        node=Sequence(
            nodes=[
                ParkArmsAction(arms=tracy.all_arms),
                PickUpAction(grasp_candidate=bolt_grasp, arm=tracy.right_arm),
                InsertScrewAction(
                    arm=tracy.right_arm,
                    graspable=bolt_annotation,
                    counterpart=plate,
                    goal_pose=target_location,
                    turn_by_hand=True,
                    hand_turns=0.1,
                ),
                PickUpAction(grasp_candidate=screwdriver_grasp, arm=tracy.right_arm),
                ScrewWithToolAction(
                    arm=tracy.right_arm,
                    grasp_candidate=bolt_grasp,
                    tool_grasp=screwdriver_grasp,
                    turns=0.5,
                    allow_gripper_collision=True,
                ),
                ParkArmsAction(arms=tracy.all_arms),
            ]
        )
    )

    executor = KinematicallySimulatedPlanExecutor(
        context=context,
        simulation_time_per_action=timedelta(minutes=5),
        pacer=NoPacing(),
    )
    try:
        executor.compile(statechart=statechart)
        executor.execute()
    finally:
        executor.close()

    assert bolt.parent_kinematic_structure_entity is plate
    assert isinstance(bolt.parent_connection, ScrewAxisConnection)
    assert bolt.parent_connection.behaves_like_a_helical_connection
    assert bolt.parent_connection.position == pytest.approx(-math.pi, abs=1e-2)
