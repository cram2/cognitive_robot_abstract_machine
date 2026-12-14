"""
Driving Robotiq grippers through the ``control_msgs/ParallelGripperCommand`` action
their drivers serve.

.. note:: Importing this module needs ``control_msgs``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from control_msgs.action import ParallelGripperCommand

from cramph.node import StatechartNode
from giskardpy.motion_statechart.tasks.gripper import (
    MoveFingers,
    MovesGripperToConfiguration,
)
from giskardpy.motion_statechart.ros2_nodes.action_servers import ActionServerTask
from semantic_digital_twin.datastructures.robots.gripper_configuration import (
    GripperConfiguration,
)
from semantic_digital_twin.robots.robotiq_85_gripper import (
    HasParallelGripperCommandServer,
)

# %% the parallel gripper command action server task


@dataclass(eq=False, repr=False, kw_only=True)
class RobotiqGripperActionServerTask(
    ActionServerTask[
        ParallelGripperCommand,
        ParallelGripperCommand.Goal,
        ParallelGripperCommand.Result,
        ParallelGripperCommand.Feedback,
    ],
    MovesGripperToConfiguration,
):
    """
    Node for calling a Robotiq ROS2 action server using the
    control_msgs/ParallelGripperCommand interface.
    """

    message_type: type[ParallelGripperCommand] = field(
        default=ParallelGripperCommand, kw_only=True
    )
    """
    The ROS2 action interface type.
    """

    target_position: float
    """
    The position to bring the connection the server's controller commands to, in that
    connection's own units: radians for the knuckle joint of a Robotiq 2F-85.
    """

    target_velocity: float = 10.0
    """
    Desired gripper joint velocity in radians per second.
    """

    target_effort: float = 50.0
    """
    Maximum gripping force or effort applied by the fingers (in Newtons / effort units,
    up to 125.0).
    """

    @classmethod
    def create_gripper_goal(
        cls,
        *,
        configuration: GripperConfiguration,
        finger_stall_minimum_time: float | None = None,
        tolerate_finger_stall: bool = False,
    ) -> StatechartNode:
        """
        Differs from :meth:`MovesGripperToConfiguration.create_gripper_goal` in driving
        a :class:`HasParallelGripperCommandServer` through its server, to the position
        `configuration` gives its
        :attr:`~HasParallelGripperCommandServer.commanded_connection`; a stall always
        counts as done.

        Any other configuration is reached as :meth:`MoveFingers.create_gripper_goal`
        reaches it.

        :raises ConnectionNotInJointStateError: If `configuration` sets no position for
            the commanded connection.
        """
        end_effector = configuration.end_effector
        if not isinstance(end_effector, HasParallelGripperCommandServer):
            return MoveFingers.create_gripper_goal(
                configuration=configuration,
                finger_stall_minimum_time=finger_stall_minimum_time,
                tolerate_finger_stall=tolerate_finger_stall,
            )
        return cls(
            action_topic=end_effector.action_topic_serving(
                state_type=configuration.joint_state.state_type
            ),
            target_position=configuration.joint_state.target_value(
                connection=end_effector.commanded_connection
            ),
        )

    def build_action_goal(self) -> None:
        self._action_goal = ParallelGripperCommand.Goal()
        self._action_goal.command.position = [float(self.target_position)]
        self._action_goal.command.velocity = [float(self.target_velocity)]
        self._action_goal.command.effort = [float(self.target_effort)]

    def is_goal_reached(self, *, result: ParallelGripperCommand.Result) -> bool:
        return result.reached_goal or result.stalled
