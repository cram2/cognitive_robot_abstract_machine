"""
The griplink tasks a gripper configuration is reached with, skipped where
``griplink_interfaces`` is not installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import pytest

pytest.importorskip("griplink_interfaces")

from griplink_interfaces.action import Flexgrip, Flexrelease, Grip
from rclpy.action import ActionServer
from rclpy.action.server import ServerGoalHandle
from rclpy.node import Node
from typing_extensions import Any

from cramph.context import StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.executor import RealTimePacer, StatechartExecutor
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.exceptions import NoGriplinkEndpoint
from giskardpy.motion_statechart.tasks.gripper import MoveFingers
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.ros2_nodes.griplink import (
    GriplinkActionServerTask,
    GriplinkFlexgripActionServerTask,
    GriplinkFlexreleaseActionServerTask,
    GriplinkGripActionServerTask,
    GriplinkPresetActionServerTask,
    GriplinkStatus,
)
from giskardpy.motion_statechart.ros_context import RosNodeAccess
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.datastructures.robots.gripper_configuration import (
    GripperStateConfiguration,
)
from semantic_digital_twin.robots.daisy import DAiSy, DAiSyLeftGripper
from semantic_digital_twin.robots.griplink_gripper import (
    GriplinkCommand,
    GriplinkFlexConfiguration,
    GriplinkGripPreset,
    GriplinkPresetConfiguration,
)
from semantic_digital_twin.world import World
from krrood.exceptions import UnboundGenericParameter
from krrood.patterns.called_positionally import called_positionally

# %% gripper stand-in


class GriplinkActionName(StrEnum):
    """
    The action names the griplink stand-ins serve under.
    """

    GRIP = "gripper/grip"
    FLEXGRIP = "gripper/flexgrip"
    FLEXRELEASE = "gripper/flexrelease"


@dataclass(kw_only=True)
class RecordingGriplinkServer:
    """
    Answers every goal of one griplink action with a fixed status and records the goals.
    """

    action: type
    """
    The griplink action the server executes.
    """

    status: GriplinkStatus
    """
    The status every result reports.
    """

    received_goals: list[Any] = field(default_factory=list)
    """
    The goals the server received, in order.
    """

    @called_positionally
    def execute(self, goal: ServerGoalHandle) -> Any:
        """
        Records the goal and finishes it with :attr:`status`.
        """
        self.received_goals.append(goal.request)
        goal.succeed()
        return self.action.Result(status=self.status)

    def serve(self, *, node: Node, action_topic: str) -> ActionServer:
        """
        :return: The action server answering goals on `action_topic` through
            :meth:`execute`.
        """
        return ActionServer(node, self.action, action_topic, self.execute)


@dataclass(eq=False, repr=False, kw_only=True)
class SubclassOfAConcreteGriplinkTask(GriplinkGripActionServerTask):
    """
    A task refining a griplink task that already binds its action.
    """


def run_until_observed(
    task: GriplinkActionServerTask,
    observation: ObservationStateValue,
    rclpy_node: Node,
) -> None:
    """
    Ticks a statechart holding `task` until `task` observes `observation`.
    """
    statechart = Statechart(context=StatechartContext(world=World()))
    statechart.add_node(node=task)
    if observation == ObservationStateValue.TRUE:
        statechart.add_node(node=EndMotion.when_true(node=task))
    else:
        statechart.add_node(node=EndMotion.when_false(node=task))
    executor = StatechartExecutor(
        context=statechart.context,
        extensions=[RosNodeAccess(ros_node=rclpy_node), MotionControl()],
        pacer=RealTimePacer(),
    )
    executor.compile(statechart=statechart)
    executor.tick_until_end()


# %% helpers


def left_gripper_of(world: World) -> DAiSyLeftGripper:
    """
    :return: The left gripper of the DAiSy in `world`.
    """
    return world.get_semantic_annotations_by_type(semantic_annotation_type=DAiSy)[
        0
    ].left_arm.end_effector


# %% the ROS action of each griplink command


def test_every_griplink_command_is_executed_as_the_ros_action_of_its_name() -> None:
    assert {
        command: task_type.message_type.__name__
        for command, task_type in GriplinkActionServerTask.task_types.items()
    } == {command: command.value for command in GriplinkCommand}


def test_a_griplink_task_is_executed_with_the_commands_of_its_subclasses() -> None:
    assert GriplinkActionServerTask.commanded_actions == frozenset(GriplinkCommand)
    assert GriplinkGripActionServerTask.commanded_actions == frozenset(
        (GriplinkCommand.GRIP,)
    )


def test_a_subclass_of_a_concrete_griplink_task_executes_the_command_of_its_action() -> (
    None
):
    assert SubclassOfAConcreteGriplinkTask.commanded_actions == frozenset(
        (GriplinkCommand.GRIP,)
    )


def test_a_griplink_task_binding_no_action_cannot_be_instantiated() -> None:
    with pytest.raises(UnboundGenericParameter):
        GriplinkPresetActionServerTask(action_topic=GriplinkActionName.GRIP)


# %% reaching a griplink configuration


def test_a_subclass_of_a_concrete_griplink_task_reaches_a_configuration_as_itself(
    daisy_world,
) -> None:
    configuration = GriplinkPresetConfiguration.from_state_type(
        end_effector=left_gripper_of(daisy_world), state_type=GripperState.CLOSE
    )

    task = SubclassOfAConcreteGriplinkTask.from_configuration(
        configuration=configuration
    )

    assert type(task) is SubclassOfAConcreteGriplinkTask


def test_a_preset_configuration_is_reached_through_the_endpoint_of_its_state(
    daisy_world,
) -> None:
    gripper = left_gripper_of(daisy_world)
    configuration = GriplinkPresetConfiguration.from_state_type(
        end_effector=gripper,
        state_type=GripperState.CLOSE,
        grip_preset=GriplinkGripPreset.PRESET_3,
    )
    endpoint = gripper.griplink_endpoint(state_type=GripperState.CLOSE)

    task = GriplinkActionServerTask.create_gripper_goal(configuration=configuration)

    assert type(task) is GriplinkActionServerTask.task_types[endpoint.command]
    assert (task.action_topic, task.grip_preset) == (
        endpoint.action_topic,
        configuration.grip_preset,
    )


def test_a_flex_configuration_is_reached_with_its_hardware_parameters(
    daisy_world,
) -> None:
    gripper = left_gripper_of(daisy_world)
    configuration = GriplinkFlexConfiguration.from_state_type(
        end_effector=gripper,
        state_type=GripperState.FLEXCLOSE,
        grip_position=0.05,
        grip_force=120.0,
        grip_velocity=0.1,
        grip_acceleration=1.0,
    )
    endpoint = gripper.griplink_endpoint(state_type=GripperState.FLEXCLOSE)

    task = GriplinkActionServerTask.create_gripper_goal(configuration=configuration)

    assert type(task) is GriplinkActionServerTask.task_types[endpoint.command]
    assert (
        task.action_topic,
        task.grip_position,
        task.grip_force,
        task.grip_velocity,
        task.grip_acceleration,
    ) == (
        endpoint.action_topic,
        configuration.grip_position,
        configuration.grip_force,
        configuration.grip_velocity,
        configuration.grip_acceleration,
    )


def test_a_configuration_of_no_griplink_kind_is_reached_with_a_finger_goal(
    daisy_world,
) -> None:
    configuration = GripperStateConfiguration.from_state_type(
        end_effector=left_gripper_of(daisy_world), state_type=GripperState.CLOSE
    )

    goal = GriplinkActionServerTask.create_gripper_goal(configuration=configuration)

    assert type(goal) is type(
        MoveFingers.create_gripper_goal(configuration=configuration)
    )


def test_a_state_served_by_an_action_of_the_other_kind_has_no_endpoint(
    daisy_world,
) -> None:
    gripper = left_gripper_of(daisy_world)
    flex_close_state = GriplinkFlexConfiguration.from_state_type(
        end_effector=gripper, state_type=GripperState.FLEXCLOSE
    ).joint_state

    with pytest.raises(NoGriplinkEndpoint):
        GriplinkActionServerTask.create_gripper_goal(
            configuration=GriplinkPresetConfiguration(
                end_effector=gripper, joint_state=flex_close_state
            )
        )


# %% defaults of the flex actions


def test_a_flex_task_fills_unset_parameters_with_the_defaults_of_its_action() -> None:
    task = GriplinkFlexreleaseActionServerTask(
        action_topic=GriplinkActionName.FLEXRELEASE
    )

    assert (
        task.grip_position,
        task.grip_force,
        task.grip_velocity,
        task.grip_acceleration,
    ) == (
        GriplinkFlexreleaseActionServerTask.default_grip_position,
        GriplinkFlexreleaseActionServerTask.default_grip_force,
        GriplinkFlexreleaseActionServerTask.default_grip_velocity,
        GriplinkFlexreleaseActionServerTask.default_grip_acceleration,
    )


# %% talking to the griplink action server


@pytest.mark.parametrize(
    "status, observation",
    [
        (GriplinkStatus.SUCCESS, ObservationStateValue.TRUE),
        (GriplinkStatus.AXIS_BLOCKED, ObservationStateValue.FALSE),
    ],
    ids=["succeeding", "failing"],
)
def test_task_observes_whether_the_server_reports_success(
    status: GriplinkStatus, observation: ObservationStateValue, rclpy_node: Node
) -> None:
    server = RecordingGriplinkServer(action=Grip, status=status).serve(
        node=rclpy_node, action_topic=GriplinkActionName.GRIP
    )
    task = GriplinkGripActionServerTask(action_topic=GriplinkActionName.GRIP)

    run_until_observed(task, observation, rclpy_node)
    server.destroy()

    assert task.on_tick() == observation


def test_preset_task_sends_its_preset(rclpy_node: Node) -> None:
    gripper = RecordingGriplinkServer(action=Grip, status=GriplinkStatus.SUCCESS)
    server = gripper.serve(node=rclpy_node, action_topic=GriplinkActionName.GRIP)
    task = GriplinkGripActionServerTask(
        action_topic=GriplinkActionName.GRIP,
        grip_preset=GriplinkGripPreset.PRESET_2,
    )

    run_until_observed(task, ObservationStateValue.TRUE, rclpy_node)
    server.destroy()

    assert [goal.index for goal in gripper.received_goals] == [task.grip_preset.value]


def test_flex_task_sends_its_parameters_in_micro_units(rclpy_node: Node) -> None:
    gripper = RecordingGriplinkServer(action=Flexgrip, status=GriplinkStatus.SUCCESS)
    server = gripper.serve(node=rclpy_node, action_topic=GriplinkActionName.FLEXGRIP)
    task = GriplinkFlexgripActionServerTask(
        action_topic=GriplinkActionName.FLEXGRIP,
        grip_position=0.05,
        grip_force=120.0,
        grip_velocity=0.1,
        grip_acceleration=1.0,
    )

    run_until_observed(task, ObservationStateValue.TRUE, rclpy_node)
    server.destroy()

    assert [
        (goal.position, goal.force, goal.speed, goal.acceleration)
        for goal in gripper.received_goals
    ] == [(50_000, 120_000, 100_000, 1_000_000)]


def test_flex_release_task_sends_its_parameters_without_a_force(
    rclpy_node: Node,
) -> None:
    gripper = RecordingGriplinkServer(action=Flexrelease, status=GriplinkStatus.SUCCESS)
    server = gripper.serve(node=rclpy_node, action_topic=GriplinkActionName.FLEXRELEASE)
    task = GriplinkFlexreleaseActionServerTask(
        action_topic=GriplinkActionName.FLEXRELEASE,
        grip_position=0.1,
        grip_velocity=0.2,
        grip_acceleration=1.5,
    )

    run_until_observed(task, ObservationStateValue.TRUE, rclpy_node)
    server.destroy()

    assert [
        (goal.position, goal.speed, goal.acceleration)
        for goal in gripper.received_goals
    ] == [(100_000, 200_000, 1_500_000)]
