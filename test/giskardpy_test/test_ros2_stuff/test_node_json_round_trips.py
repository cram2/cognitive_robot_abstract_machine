"""
Every motion statechart node class that talks to ROS sent through JSON inside a
statechart.
"""

from __future__ import annotations

from enum import StrEnum
from functools import partial

import pytest
from control_msgs.action import ParallelGripperCommand
from geometry_msgs.msg import WrenchStamped
from griplink_interfaces.action import Flexgrip, Flexrelease, Grip, Release
from nav2_msgs.action import NavigateToPose
from pr2_controllers_msgs.action import Pr2GripperCommand
from rclpy.action import ActionServer
from rclpy.action.server import ServerGoalHandle
from rclpy.node import Node
from typing_extensions import Any, Iterator

from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from cramph.node import StatechartNode
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart import ros2_nodes
from giskardpy.motion_statechart.ros2_nodes.force_torque_monitor import (
    ForceImpactMonitor,
    ForceTorqueNode,
)
from giskardpy.motion_statechart.ros2_nodes.griplink import (
    GriplinkFlexgripActionServerTask,
    GriplinkFlexreleaseActionServerTask,
    GriplinkGripActionServerTask,
    GriplinkReleaseActionServerTask,
)
from giskardpy.motion_statechart.ros2_nodes.action_servers import (
    NavigateActionServerTask,
)
from giskardpy.motion_statechart.ros2_nodes.pr2_gripper import (
    PR2GripperActionServerTask,
)
from giskardpy.motion_statechart.ros2_nodes.robotiq import (
    RobotiqGripperActionServerTask,
)
from giskardpy.motion_statechart.ros2_nodes.topics import (
    PublishOnStart,
    TopicNode,
    TopicPublisherNode,
    TopicSubscriberNode,
    WaitForMessage,
)
from giskardpy.motion_statechart.ros_context import RosNodeAccess
from krrood_spatial_math.spatial_types import Pose3Dimensional

from ..motion_control_context import create_context_with_motion_control
from ...statechart_json_round_trip import (
    NodeRoundTripCase,
    NodeRoundTripTests,
    concrete_node_types,
)

# %% nodes of the cases


class RosName(StrEnum):
    """
    The names the nodes of the cases talk to ROS under.
    """

    WRENCH_TOPIC = "wrench"
    NAVIGATION_ACTION = "navigate"
    GRIP_ACTION = "grip"
    RELEASE_ACTION = "release"
    FLEXGRIP_ACTION = "flexgrip"
    FLEXRELEASE_ACTION = "flexrelease"
    ROBOTIQ_GRIPPER_ACTION = "robotiq_gripper"
    PR2_GRIPPER_ACTION = "pr2_gripper"


def _cases() -> list[NodeRoundTripCase]:
    """
    :return: One case per motion statechart node class that talks to ROS.
    """
    return [
        NodeRoundTripCase(
            node_type=ForceTorqueNode,
            build_nodes=lambda world: [
                ForceTorqueNode(topic_name=RosName.WRENCH_TOPIC)
            ],
        ),
        NodeRoundTripCase(
            node_type=ForceImpactMonitor,
            build_nodes=lambda world: [
                ForceImpactMonitor(topic_name=RosName.WRENCH_TOPIC, force_threshold=10)
            ],
        ),
        NodeRoundTripCase(
            node_type=WaitForMessage,
            build_nodes=lambda world: [
                WaitForMessage(topic_name=RosName.WRENCH_TOPIC, msg_type=WrenchStamped)
            ],
        ),
        NodeRoundTripCase(
            node_type=PublishOnStart,
            build_nodes=lambda world: [
                PublishOnStart(topic_name=RosName.WRENCH_TOPIC, msg=WrenchStamped())
            ],
        ),
        NodeRoundTripCase(
            node_type=NavigateActionServerTask,
            build_nodes=lambda world: [
                NavigateActionServerTask(
                    action_topic=RosName.NAVIGATION_ACTION,
                    target_pose=Pose3Dimensional.from_xyz_rpy(
                        x=0.1, reference_frame=world.root
                    ),
                    base_link=world.get_kinematic_structure_entity_by_name(name="tip"),
                )
            ],
        ),
        NodeRoundTripCase(
            node_type=GriplinkGripActionServerTask,
            build_nodes=lambda world: [
                GriplinkGripActionServerTask(action_topic=RosName.GRIP_ACTION)
            ],
        ),
        NodeRoundTripCase(
            node_type=GriplinkReleaseActionServerTask,
            build_nodes=lambda world: [
                GriplinkReleaseActionServerTask(action_topic=RosName.RELEASE_ACTION)
            ],
        ),
        NodeRoundTripCase(
            node_type=GriplinkFlexgripActionServerTask,
            build_nodes=lambda world: [
                GriplinkFlexgripActionServerTask(
                    action_topic=RosName.FLEXGRIP_ACTION, grip_position=0.05
                )
            ],
        ),
        NodeRoundTripCase(
            node_type=GriplinkFlexreleaseActionServerTask,
            build_nodes=lambda world: [
                GriplinkFlexreleaseActionServerTask(
                    action_topic=RosName.FLEXRELEASE_ACTION, grip_position=0.05
                )
            ],
        ),
        NodeRoundTripCase(
            node_type=RobotiqGripperActionServerTask,
            build_nodes=lambda world: [
                RobotiqGripperActionServerTask(
                    action_topic=RosName.ROBOTIQ_GRIPPER_ACTION, target_position=0.03
                )
            ],
        ),
        NodeRoundTripCase(
            node_type=PR2GripperActionServerTask,
            build_nodes=lambda world: [
                PR2GripperActionServerTask(
                    action_topic=RosName.PR2_GRIPPER_ACTION, target_gap=0.03
                )
            ],
        ),
    ]


def _node_types_never_added_to_a_statechart() -> set[type[StatechartNode]]:
    """
    :return: The node classes that only hold what their subclasses share.
    """
    return {TopicNode, TopicSubscriberNode, TopicPublisherNode}


# %% sender and receiver


@pytest.fixture(params=_cases(), ids=lambda case: case.node_type.__name__)
def case(request: pytest.FixtureRequest) -> NodeRoundTripCase:
    return request.param


def _reach_the_goal_at_once(goal: ServerGoalHandle) -> NavigateToPose.Result:
    goal.succeed()
    return NavigateToPose.Result()


@pytest.fixture(autouse=True)
def navigation_action_server(rclpy_node: Node) -> Iterator[ActionServer]:
    """
    :return: The action server the navigation task waits for before it is built.
    """
    server = ActionServer(
        rclpy_node,
        NavigateToPose,
        RosName.NAVIGATION_ACTION,
        _reach_the_goal_at_once,
    )
    yield server
    server.destroy()


@pytest.fixture(autouse=True)
def gripper_action_servers(rclpy_node: Node) -> Iterator[list[ActionServer]]:
    """
    :return: The action servers the gripper tasks wait for before they are built.
    """
    servers = [
        ActionServer(
            rclpy_node, action, name, partial(_finish_the_goal_at_once, action)
        )
        for action, name in (
            (Grip, RosName.GRIP_ACTION),
            (Release, RosName.RELEASE_ACTION),
            (Flexgrip, RosName.FLEXGRIP_ACTION),
            (Flexrelease, RosName.FLEXRELEASE_ACTION),
            (ParallelGripperCommand, RosName.ROBOTIQ_GRIPPER_ACTION),
            (Pr2GripperCommand, RosName.PR2_GRIPPER_ACTION),
        )
    ]
    yield servers
    for server in servers:
        server.destroy()


def _finish_the_goal_at_once(action: type, goal: ServerGoalHandle) -> Any:
    """
    :return: The result of `action` that ends `goal` successfully.
    """
    goal.succeed()
    return action.Result()


@pytest.fixture()
def cases() -> list[NodeRoundTripCase]:
    return _cases()


@pytest.fixture()
def node_types_needing_a_case() -> set[type[StatechartNode]]:
    return concrete_node_types(ros2_nodes) - _node_types_never_added_to_a_statechart()


@pytest.fixture()
def sending_context(
    case: NodeRoundTripCase, request: pytest.FixtureRequest, rclpy_node: Node
) -> StatechartContext:
    context = create_context_with_motion_control(
        request.getfixturevalue(case.world_fixture)
    )
    RosNodeAccess(ros_node=rclpy_node).extend_context(context=context)
    return context


@pytest.fixture()
def receiving_executor(
    case: NodeRoundTripCase, request: pytest.FixtureRequest, rclpy_node: Node
) -> StatechartExecutor:
    return StatechartExecutor(
        context=StatechartContext(world=request.getfixturevalue(case.world_fixture)),
        extensions=[RosNodeAccess(ros_node=rclpy_node), MotionControl()],
    )


# %% round trips


class TestRosNodeRoundTrips(NodeRoundTripTests):
    pass
