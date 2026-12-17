"""
The real DAiSy driving its grippers through their griplink action servers, skipped where
``griplink_interfaces`` is not installed.
"""

from __future__ import annotations

from copy import deepcopy

import pytest

pytest.importorskip("griplink_interfaces")

from coraplex.griplink_grippers import RealDAiSyPlanExecutor
from coraplex.robot_plans.actions.core.pick_up import GraspingAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveFingersToWidthAction,
    SetGripperAction,
)
from cramph.context import ContextExtension, StatechartContext
from giskardpy.motion_statechart.tasks.gripper import MoveFingers
from giskardpy.motion_statechart.ros2_nodes.griplink import (
    GriplinkActionServerTask,
    GriplinkPresetActionServerTask,
)
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.robots.daisy import DAiSy, DAiSyLeftGripper
from semantic_digital_twin.robots.griplink_gripper import GriplinkFlexConfiguration

from .test_robot_specific_plan_transformations import prepared, top_down_grasp_of_a_box
from ...plan_running import robot_executor, robot_extensions, world_of

# %% helpers


@pytest.fixture
def daisy_extensions(daisy_world) -> list[ContextExtension]:
    world = deepcopy(daisy_world)
    return robot_extensions(
        world.get_semantic_annotations_by_type(semantic_annotation_type=DAiSy)[0]
    )


def real_daisy_executor(extensions: list[ContextExtension]) -> RealDAiSyPlanExecutor:
    """
    :param extensions: The context extensions of the plan, holding a
        :class:`~coraplex.plans.context_extensions.RobotAccess` of DAiSy.
    :return: An executor sending plans to the real DAiSy.
    """
    return RealDAiSyPlanExecutor(
        context=StatechartContext.with_extensions(
            world=world_of(extensions), extensions=extensions
        )
    )


def left_gripper_of(extensions: list[ContextExtension]) -> DAiSyLeftGripper:
    """
    :return: The left gripper of the DAiSy in `extensions`.
    """
    return (
        world_of(extensions)
        .get_semantic_annotations_by_type(semantic_annotation_type=DAiSy)[0]
        .left_arm.end_effector
    )


# %% the gripper states


def test_the_real_daisy_moves_its_gripper_to_a_preset_state_through_the_griplink_server(
    daisy_extensions,
) -> None:
    """
    The real Daisy moves its gripper to a preset state through the action of the
    Griplink server for that state.
    """
    gripper = left_gripper_of(daisy_extensions)
    configuration = gripper.default_configuration(state_type=GripperState.CLOSE)

    action = prepared(
        SetGripperAction(gripper_configuration=configuration),
        real_daisy_executor(daisy_extensions),
    )

    endpoint = gripper.griplink_endpoint(state_type=GripperState.CLOSE)
    assert type(action.goal) is GriplinkActionServerTask.task_types[endpoint.command]
    assert action.goal.action_topic == endpoint.action_topic


def test_the_real_daisy_moves_its_gripper_to_a_width_through_the_griplink_server(
    daisy_extensions,
) -> None:
    """
    The real Daisy moves its gripper to a width through the flexible action of the
    Griplink server.
    """
    gripper = left_gripper_of(daisy_extensions)
    configuration = GriplinkFlexConfiguration.from_state_type(
        end_effector=gripper, state_type=GripperState.FLEXCLOSE, grip_position=0.04
    )

    action = prepared(
        SetGripperAction(gripper_configuration=configuration),
        real_daisy_executor(daisy_extensions),
    )

    endpoint = gripper.griplink_endpoint(state_type=GripperState.FLEXCLOSE)
    assert type(action.goal) is GriplinkActionServerTask.task_types[endpoint.command]
    assert action.goal.grip_position == configuration.grip_position


def test_a_daisy_driven_by_a_standalone_giskard_moves_its_fingers_with_a_giskard_goal(
    daisy_extensions,
) -> None:
    """
    A Daisy run by a standalone Giskard moves its fingers with the motion goal any robot
    would use.
    """
    configuration = left_gripper_of(daisy_extensions).default_configuration(
        state_type=GripperState.CLOSE
    )

    action = prepared(
        SetGripperAction(gripper_configuration=configuration),
        robot_executor(daisy_extensions),
    )

    assert type(action.goal) is type(
        MoveFingers.create_gripper_goal(configuration=configuration)
    )


# %% grasping


def test_the_real_daisy_opens_and_shuts_its_gripper_on_a_grasp_through_the_griplink_server(
    daisy_extensions,
) -> None:
    """
    On a grasp the real Daisy opens and then shuts its gripper through the preset
    actions of the Griplink server.
    """
    grasp = top_down_grasp_of_a_box(daisy_extensions)
    arm = (
        world_of(daisy_extensions)
        .get_semantic_annotations_by_type(semantic_annotation_type=DAiSy)[0]
        .left_arm
    )

    action = prepared(
        GraspingAction(grasp_candidate=grasp, arm=arm),
        real_daisy_executor(daisy_extensions),
    )

    assert action.gripper_goal_type is GriplinkActionServerTask
    assert not any(
        isinstance(node, MoveFingersToWidthAction) for node in action.descendants
    )
    assert [
        node.action_topic
        for node in action.descendants
        if isinstance(node, GriplinkPresetActionServerTask)
    ] == [
        arm.end_effector.griplink_endpoint(state_type=state).action_topic
        for state in (GripperState.OPEN, GripperState.CLOSE)
    ]
