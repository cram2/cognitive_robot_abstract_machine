"""
Inputs that write ROS topics and tf frames into the world state.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from typing_extensions import Union

from semantic_digital_twin.adapters.ros.latest_message_subscriber import (
    LatestMessageSubscriber,
    MessageType,
)
from semantic_digital_twin.adapters.ros.tfwrapper import TFWrapper
from semantic_digital_twin.adapters.ros.ros2_node import HasROS2Node
from semantic_digital_twin.exceptions import (
    AlreadyTrackedByTfFrameError,
    ConnectionCannotBeTrackedByTfFrameError,
)
from semantic_digital_twin.input_synchronization import InputSynchronizer
from semantic_digital_twin.robots.input_source import (
    BasePoseSource,
    JointPositionSource,
)
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.world_description.connections import (
    ActiveConnection1DOF,
    Connection6DoF,
    DifferentialDrive,
    OmniDrive,
)

# %% base classes


@dataclass
class TopicInputSynchronizer(
    LatestMessageSubscriber[MessageType], InputSynchronizer, ABC
):
    """
    Applies the latest message of a topic on demand.
    """

    def apply(self) -> bool:
        message = self.take_message()
        if message is None:
            return False
        self.apply_message(message)
        return True

    def take_message(self) -> MessageType | None:
        """
        The message to write in this cycle, or ``None`` when there is nothing to write.
        """
        return self.latest_message

    @abstractmethod
    def apply_message(self, message: MessageType) -> None:
        """
        Write the message into the world state.
        """


# %% joint states


@dataclass(kw_only=True)
class JointSelection:
    """
    The joints of a joint state message that a synchronizer writes.

    Holds for every message that reports the same joints in the same order, until the
    model of the world changes.
    """

    reported_joint_names: list[str]
    """
    The names of the joints the message reports a position for, in its order.
    """

    world_model_version: int
    """
    The version of the world model the connections belong to.
    """

    connections: dict[int, ActiveConnection1DOF]
    """
    The connections to write, by the index of their position in the message.
    """


@dataclass
class JointStateInputSynchronizer(TopicInputSynchronizer[JointState], ABC):
    """
    Writes the positions of a joint state message into the world state.

    A message reports the position of each joint, with the joint's multiplier and offset
    applied, so a mimic joint reported next to the joint it mimics leaves both where the
    message put them.
    """

    _joint_selection: JointSelection | None = field(
        init=False, default=None, repr=False, compare=False
    )
    """
    The selection of the last message that was written.
    """

    def apply_message(self, message: JointState) -> None:
        reported_joint_names = message.name[: len(message.position)]
        selection = self._joint_selection
        if (
            selection is None
            or selection.world_model_version
            != self.world.get_world_model_manager().version
            or selection.reported_joint_names != reported_joint_names
        ):
            selection = self.select_joints(reported_joint_names=reported_joint_names)
            self._joint_selection = selection
        for index, connection in selection.connections.items():
            self.world.state[connection.raw_dof.id].position = (
                message.position[index] - connection.offset
            ) / connection.multiplier

    def select_joints(self, *, reported_joint_names: list[str]) -> JointSelection:
        """
        Find the connections this synchronizer writes among the reported joints.

        :param reported_joint_names: The names of the joints a message reports a
            position for, in its order.
        :return: The connections to write, for the current model of the world.
        """
        connections = {}
        for index, joint_name in enumerate(reported_joint_names):
            connection = self.world.get_connection_by_name(joint_name)
            if self.writes(connection):
                connections[index] = connection
        return JointSelection(
            reported_joint_names=reported_joint_names,
            world_model_version=self.world.get_world_model_manager().version,
            connections=connections,
        )

    def writes(self, connection: ActiveConnection1DOF) -> bool:
        """
        Whether the position this synchronizer received for a connection is its to
        write.

        :param connection: The connection the message reports a position for.
        """
        return True

    @abstractmethod
    def take_message(self) -> JointState | None:
        """
        The message to write in this cycle, or ``None`` when there is nothing to write.

        Each joint state synchronizer decides here whether writing a message consumes
        it.
        """


@dataclass
class PendingJointStateSynchronizer(JointStateInputSynchronizer):
    """
    Writes every joint state message exactly once, leaving nothing pending.

    Reports that it wrote nothing in cycles without a new message, so that the world
    state is not announced for positions the observers already know.
    """

    def take_message(self) -> JointState | None:
        message = self.latest_message
        self.latest_message = None
        return message


@dataclass
class LatestJointStateSynchronizer(JointStateInputSynchronizer):
    """
    Writes the most recent joint state message in every cycle, however old it is.

    Keeps the world state on the last measurement of the robot even when the cycle
    itself moved the state away from it, as a control cycle does when it integrates the
    commanded velocities.
    """

    def take_message(self) -> JointState | None:
        return self.latest_message


@dataclass
class SubscribedJointPositionSource(
    JointStateInputSynchronizer, JointPositionSource, ABC
):
    """
    The joint positions one robot part reports on a ROS 2 topic.

    A robot publishes all of its joints on one topic, so this source writes only the
    connections of the part it is attached to and leaves the rest of the robot to
    whatever reads it.
    """

    connections: list[ActiveConnection1DOF] = field(kw_only=True)
    """
    The connections of the part this source is attached to.
    """

    def writes(self, connection: ActiveConnection1DOF) -> bool:
        return connection in self.connections


@dataclass
class PendingJointPositionSource(
    SubscribedJointPositionSource, PendingJointStateSynchronizer
):
    """
    The joint positions of one robot part, written once per message the robot publishes.
    """

    def rewriting_every_cycle(self) -> LatestJointPositionSource:
        return LatestJointPositionSource(
            world=self.world,
            node=self.node,
            topic_name=self.topic_name,
            connections=self.connections,
        )


@dataclass
class LatestJointPositionSource(
    SubscribedJointPositionSource, LatestJointStateSynchronizer
):
    """
    The joint positions of one robot part, written again in every cycle however old the
    last message is.
    """


# %% base pose


@dataclass
class OdometrySynchronizer(TopicInputSynchronizer[Odometry]):
    """
    Writes the pose of an odometry message into a drive connection.
    """

    connection: Union[OmniDrive, DifferentialDrive] = field(kw_only=True)
    """
    The drive connection whose origin follows the odometry.
    """

    def apply_message(self, message: Odometry) -> None:
        pose = message.pose.pose
        self.connection.origin = HomogeneousTransformationMatrix.from_xyz_quaternion(
            pos_x=pose.position.x,
            pos_y=pose.position.y,
            pos_z=pose.position.z,
            quat_w=pose.orientation.w,
            quat_x=pose.orientation.x,
            quat_y=pose.orientation.y,
            quat_z=pose.orientation.z,
        )


@dataclass
class SubscribedBasePoseSource(OdometrySynchronizer, BasePoseSource):
    """
    The pose a real mobile base reports as odometry on a ROS 2 topic.
    """


@dataclass
class TfFrameSynchronizer(InputSynchronizer, HasROS2Node):
    """
    Writes tf transforms into 6 degree of freedom connections.
    """

    connection_to_frames: dict[Connection6DoF, tuple[str, str]] = field(
        init=False, default_factory=dict
    )
    """
    Maps each tracked connection to its tf parent and child frame.
    """

    tf_wrapper: TFWrapper = field(init=False)
    """
    Provides the tf lookups.
    """

    def __post_init__(self):
        self.tf_wrapper = TFWrapper(node=self.node)

    def track(
        self, connection: Connection6DoF, tf_parent_frame: str, tf_child_frame: str
    ) -> None:
        """
        Make the origin of ``connection`` follow the transform between the two frames.

        :raises AlreadyTrackedByTfFrameError: If the connection is already tracked.
        :raises ConnectionCannotBeTrackedByTfFrameError: If the connection has not
            exactly 6 degrees of freedom.
        """
        if connection in self.connection_to_frames:
            raise AlreadyTrackedByTfFrameError(
                connection_name=str(connection.name),
                tf_parent_frame=self.connection_to_frames[connection][0],
                tf_child_frame=self.connection_to_frames[connection][1],
            )
        if not isinstance(connection, Connection6DoF):
            raise ConnectionCannotBeTrackedByTfFrameError(connection=connection)
        self.connection_to_frames[connection] = (tf_parent_frame, tf_child_frame)

    def apply(self) -> bool:
        for connection, (
            tf_parent_frame,
            tf_child_frame,
        ) in self.connection_to_frames.items():
            parent_T_child = self.tf_wrapper.lookup_pose(
                target_frame=tf_parent_frame, source_frame=tf_child_frame
            ).pose
            connection.origin = HomogeneousTransformationMatrix.from_xyz_quaternion(
                pos_x=parent_T_child.position.x,
                pos_y=parent_T_child.position.y,
                pos_z=parent_T_child.position.z,
                quat_w=parent_T_child.orientation.w,
                quat_x=parent_T_child.orientation.x,
                quat_y=parent_T_child.orientation.y,
                quat_z=parent_T_child.orientation.z,
                reference_frame=connection.parent,
                child_frame=connection.child,
            )
        return bool(self.connection_to_frames)
