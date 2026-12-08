"""
Tests for the synchronizers that write ROS topics and tf frames into the world state.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing_extensions import Any, Optional

import pytest
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from numpy.testing import assert_allclose
from rclpy._rclpy_pybind11 import RCLError
from rclpy.node import Node
from rclpy.subscription import Subscription
from sensor_msgs.msg import JointState

from semantic_digital_twin.adapters.ros.input_synchronization import (
    LatestJointPositionSource,
    LatestJointStateSynchronizer,
    OdometrySynchronizer,
    PendingJointPositionSource,
    PendingJointStateSynchronizer,
    SubscribedBasePoseSource,
    TfFrameSynchronizer,
    TopicInputSynchronizer,
)
from semantic_digital_twin.adapters.ros.exceptions import BaseWithoutDriveError
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import (
    AlreadyTrackedByTfFrameError,
    ConnectionCannotBeTrackedByTfFrameError,
    UnboundMessageTypeError,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    ActiveConnection1DOF,
    Connection6DoF,
    FixedConnection,
    OmniDrive,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.world_entity import Body

# %% mimics and helpers


@dataclass(kw_only=True)
class UnparameterizedTopicSynchronizer(TopicInputSynchronizer):
    """
    A topic synchronizer that never bound the type of its messages.
    """

    def apply_message(self, message: Any) -> None:
        pass


@dataclass(kw_only=True)
class RecordedTransformLookup:
    """
    Answers every lookup with one recorded transform, standing in for tf.
    """

    parent_T_child: PoseStamped
    """
    The transform handed back to the caller.
    """

    def lookup_pose(self, *, target_frame: str, source_frame: str) -> PoseStamped:
        return self.parent_T_child


def subscriptions_on_topic(node: Node, topic_name: str) -> list[Subscription]:
    """
    The subscriptions a node holds on the given fully qualified topic.
    """
    return [
        subscription
        for subscription in node.subscriptions
        if subscription.topic_name == topic_name
    ]


def latest_message_field_type(synchronizer_type: type) -> Any:
    """
    The declared type of the buffered message of a synchronizer class.
    """
    [message_field] = [
        field for field in fields(synchronizer_type) if field.name == "latest_message"
    ]
    return message_field.type


def joint_state_message(joint_name: str, position: float) -> JointState:
    """
    A joint state message that reports one position for one joint.
    """
    message = JointState()
    message.name = [joint_name]
    message.position = [position]
    return message


def odometry_message(pose: HomogeneousTransformationMatrix3Dimensional) -> Odometry:
    """
    An odometry message that reports the given pose.
    """
    quaternion = pose.rotation_matrix.quaternion.to_np()
    position = pose.position.to_np()
    message = Odometry()
    message.pose.pose.position.x = float(position[0])
    message.pose.pose.position.y = float(position[1])
    message.pose.pose.position.z = float(position[2])
    message.pose.pose.orientation.x = float(quaternion[0])
    message.pose.pose.orientation.y = float(quaternion[1])
    message.pose.pose.orientation.z = float(quaternion[2])
    message.pose.pose.orientation.w = float(quaternion[3])
    return message


def make_pose_stamped(
    position_x: float, position_y: float, position_z: float
) -> PoseStamped:
    """
    A translation-only pose message at the given coordinates.
    """
    pose_stamped = PoseStamped()
    pose_stamped.pose.position.x = position_x
    pose_stamped.pose.position.y = position_y
    pose_stamped.pose.position.z = position_z
    pose_stamped.pose.orientation.w = 1.0
    return pose_stamped


@pytest.fixture()
def omni_drive_world() -> World:
    """
    A world whose root is connected to a base body by an omni drive.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        base = Body(name=PrefixedName(name="base"))
        world.add_connection(
            connection=OmniDrive.create_with_dofs(world=world, parent=root, child=base)
        )
    return world


@pytest.fixture()
def omni_drive_world_with_cabin(omni_drive_world: World) -> World:
    """
    :func:`omni_drive_world` with a cabin that can be moved anywhere, standing apart
    from the base.
    """
    with omni_drive_world.modify_world():
        cabin = Body(name=PrefixedName(name="cabin"))
        cabin_connection = Connection6DoF.create_with_dofs(
            world=omni_drive_world, parent=omni_drive_world.root, child=cabin
        )
        omni_drive_world.add_connection(connection=cabin_connection)
    cabin_connection.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0.5, y=3.0, reference_frame=omni_drive_world.root
    )
    return omni_drive_world


@pytest.fixture()
def world_with_two_connections() -> tuple[
    World, ActiveConnection1DOF, ActiveConnection1DOF
]:
    """
    A world whose root drives two separate one degree of freedom connections, standing
    for the joints of two different robot parts.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        part_body = Body(name=PrefixedName(name="part_body"))
        other_body = Body(name=PrefixedName(name="other_body"))
        part_connection = ScrewAxisConnection.create_with_dofs(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            world=world,
            parent=root,
            child=part_body,
        )
        other_connection = ScrewAxisConnection.create_with_dofs(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            world=world,
            parent=root,
            child=other_body,
        )
        world.add_connection(connection=part_connection)
        world.add_connection(connection=other_connection)
    return world, part_connection, other_connection


@pytest.fixture()
def two_part_sources_of_one_topic(
    rclpy_node, world_with_two_connections
) -> tuple[PendingJointPositionSource, PendingJointPositionSource]:
    """
    The sources of two robot parts whose joints a robot publishes on the same topic.
    """
    world, part_connection, other_connection = world_with_two_connections
    return (
        PendingJointPositionSource(
            world=world,
            node=rclpy_node,
            topic_name="joint_states",
            connections=[part_connection],
        ),
        PendingJointPositionSource(
            world=world,
            node=rclpy_node,
            topic_name="joint_states",
            connections=[other_connection],
        ),
    )


@pytest.fixture()
def tracked_connection(world_with_two_bodies):
    """
    A world whose two bodies are joined by a tracked 6 degree of freedom connection.
    """
    world, parent, child = world_with_two_bodies
    with world.modify_world():
        connection = Connection6DoF.create_with_dofs(
            world=world, parent=parent, child=child
        )
        world.add_connection(connection=connection)
    return world, connection


@pytest.fixture()
def world_with_mimic_joint() -> tuple[
    World, ActiveConnection1DOF, ActiveConnection1DOF
]:
    """
    A world whose root drives a joint and a mimic joint that moves twice as far, shifted
    by 0.1, both driven by the degree of freedom of the first.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        driving_body = Body(name=PrefixedName(name="driving_body"))
        mimicking_body = Body(name=PrefixedName(name="mimicking_body"))
        driving_connection = ScrewAxisConnection.create_with_dofs(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            world=world,
            parent=root,
            child=driving_body,
        )
        mimic_connection = ScrewAxisConnection(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            name=PrefixedName(name="mimic_connection"),
            parent=root,
            child=mimicking_body,
            multiplier=2.0,
            offset=0.1,
            raw_dof=driving_connection.raw_dof,
        )
        world.add_connection(connection=driving_connection)
        world.add_connection(connection=mimic_connection)
    return world, driving_connection, mimic_connection


# %% message type resolution


def test_joint_state_synchronizers_read_joint_state_messages():
    assert PendingJointStateSynchronizer.message_type() is JointState
    assert LatestJointStateSynchronizer.message_type() is JointState


def test_odometry_synchronizer_reads_odometry_messages():
    assert OdometrySynchronizer.message_type() is Odometry


def test_the_source_of_a_part_reads_the_same_messages_as_the_synchronizer_it_is():
    assert PendingJointPositionSource.message_type() is JointState
    assert LatestJointPositionSource.message_type() is JointState
    assert SubscribedBasePoseSource.message_type() is Odometry


def test_synchronizer_without_bound_message_type_is_rejected():
    with pytest.raises(UnboundMessageTypeError):
        UnparameterizedTopicSynchronizer.message_type()
    with pytest.raises(UnboundMessageTypeError):
        TopicInputSynchronizer.message_type()


def test_joint_state_synchronizers_buffer_joint_state_messages():
    assert (
        latest_message_field_type(PendingJointStateSynchronizer) == Optional[JointState]
    )
    assert (
        latest_message_field_type(LatestJointStateSynchronizer) == Optional[JointState]
    )


def test_odometry_synchronizer_buffers_odometry_messages():
    assert latest_message_field_type(OdometrySynchronizer) == Optional[Odometry]


# %% writing joint states


def test_pending_joint_state_synchronizer_writes_a_message_once(
    rclpy_node, mini_world: World
):
    [connection] = mini_world.connections
    synchronizer = PendingJointStateSynchronizer(
        world=mini_world, node=rclpy_node, topic_name="joint_states"
    )
    synchronizer.latest_message = joint_state_message(connection.name.name, 0.42)

    assert synchronizer.apply() is True
    assert mini_world.state[connection.raw_dof.id].position == 0.42
    assert synchronizer.apply() is False


def test_latest_joint_state_synchronizer_rewrites_its_message_every_cycle(
    rclpy_node, mini_world: World
):
    [connection] = mini_world.connections
    synchronizer = LatestJointStateSynchronizer(
        world=mini_world, node=rclpy_node, topic_name="joint_states"
    )
    synchronizer.latest_message = joint_state_message(connection.name.name, 0.42)

    assert synchronizer.apply() is True
    mini_world.state[connection.raw_dof.id].position = 1.0
    assert synchronizer.apply() is True
    assert mini_world.state[connection.raw_dof.id].position == 0.42


def test_a_mimic_joint_reported_with_its_driving_joint_leaves_it_where_reported(
    rclpy_node, world_with_mimic_joint
):
    world, driving_connection, mimic_connection = world_with_mimic_joint
    synchronizer = PendingJointStateSynchronizer(
        world=world, node=rclpy_node, topic_name="joint_states"
    )
    message = JointState()
    message.name = [driving_connection.name.name, mimic_connection.name.name]
    message.position = [0.2, 0.5]
    synchronizer.latest_message = message

    assert synchronizer.apply() is True
    assert driving_connection.position == pytest.approx(0.2)
    assert mimic_connection.position == pytest.approx(0.5)


def test_synchronizer_writes_nothing_without_a_message(rclpy_node, mini_world: World):
    [connection] = mini_world.connections
    position_before_apply = mini_world.state[connection.raw_dof.id].position
    synchronizer = PendingJointStateSynchronizer(
        world=mini_world, node=rclpy_node, topic_name="joint_states"
    )

    assert synchronizer.apply() is False
    assert mini_world.state[connection.raw_dof.id].position == position_before_apply


# %% writing the joints of one robot part


def test_the_source_of_a_part_writes_the_joints_of_that_part(
    rclpy_node, world_with_two_connections
):
    world, part_connection, other_connection = world_with_two_connections
    source = PendingJointPositionSource(
        world=world,
        node=rclpy_node,
        topic_name="joint_states",
        connections=[part_connection],
    )
    source.latest_message = joint_state_message(part_connection.name.name, 0.42)

    assert source.apply() is True
    assert world.state[part_connection.raw_dof.id].position == 0.42


def test_the_source_of_a_part_leaves_the_joints_of_another_part_alone(
    rclpy_node, world_with_two_connections
):
    world, part_connection, other_connection = world_with_two_connections
    position_before_apply = world.state[other_connection.raw_dof.id].position
    source = PendingJointPositionSource(
        world=world,
        node=rclpy_node,
        topic_name="joint_states",
        connections=[part_connection],
    )
    source.latest_message = joint_state_message(other_connection.name.name, 0.42)

    assert source.apply() is True
    assert world.state[other_connection.raw_dof.id].position == position_before_apply


# %% the reader a loop that moves the state away from the robot needs


def test_a_part_source_hands_out_a_rewriting_reader_of_the_same_topic(
    rclpy_node, world_with_two_connections
):
    world, part_connection, _ = world_with_two_connections
    source = PendingJointPositionSource(
        world=world,
        node=rclpy_node,
        topic_name="joint_states",
        connections=[part_connection],
    )

    rewriting_source = source.rewriting_every_cycle()

    assert isinstance(rewriting_source, LatestJointPositionSource)
    assert rewriting_source.topic_name == source.topic_name
    assert rewriting_source.connections == source.connections


def test_a_rewriting_part_source_writes_its_message_every_cycle(
    rclpy_node, world_with_two_connections
):
    world, part_connection, _ = world_with_two_connections
    source = LatestJointPositionSource(
        world=world,
        node=rclpy_node,
        topic_name="joint_states",
        connections=[part_connection],
    )
    source.latest_message = joint_state_message(part_connection.name.name, 0.42)

    assert source.apply() is True
    world.state[part_connection.raw_dof.id].position = 1.0
    assert source.apply() is True
    assert world.state[part_connection.raw_dof.id].position == 0.42


def test_an_input_that_already_rewrites_hands_out_itself(
    rclpy_node, omni_drive_world: World
):
    source = SubscribedBasePoseSource(
        world=omni_drive_world,
        node=rclpy_node,
        topic_name="odom",
        base=omni_drive_world.get_body_by_name(name="base"),
    )

    assert source.rewriting_every_cycle() is source


# %% releasing a part source


@pytest.mark.parametrize(
    "source_type", [PendingJointPositionSource, LatestJointPositionSource]
)
def test_closing_the_source_of_a_part_destroys_its_subscription(
    rclpy_node, world_with_two_connections, source_type
):
    world, part_connection, _ = world_with_two_connections
    source = source_type(
        world=world,
        node=rclpy_node,
        topic_name="joint_states",
        connections=[part_connection],
    )
    subscription = source.subscription

    source.close()

    assert subscription not in rclpy_node.subscriptions


def test_closing_the_source_of_a_base_destroys_its_subscription(
    rclpy_node, omni_drive_world: World
):
    source = SubscribedBasePoseSource(
        world=omni_drive_world,
        node=rclpy_node,
        topic_name="odom",
        base=omni_drive_world.get_body_by_name(name="base"),
    )
    subscription = source.subscription

    source.close()

    assert subscription not in rclpy_node.subscriptions


# %% sharing one subscription between the readers of a topic


def test_readers_of_one_topic_share_one_subscription(
    rclpy_node, two_part_sources_of_one_topic
):
    source, other_source = two_part_sources_of_one_topic

    assert subscriptions_on_topic(rclpy_node, source.topic_name) == [
        source.subscription
    ]
    assert other_source.subscription is source.subscription


def test_a_rewriting_reader_shares_the_subscription_of_its_source(
    two_part_sources_of_one_topic,
):
    source, _ = two_part_sources_of_one_topic

    rewriting_source = source.rewriting_every_cycle()

    assert rewriting_source.subscription is source.subscription


def test_one_message_reaches_every_reader_of_a_topic(two_part_sources_of_one_topic):
    source, other_source = two_part_sources_of_one_topic
    message = joint_state_message("joint", 0.42)

    source.subscription.callback(message)

    assert source.latest_message is message
    assert other_source.latest_message is message


def test_a_reader_consuming_a_message_leaves_it_to_the_other_readers(
    two_part_sources_of_one_topic,
):
    source, other_source = two_part_sources_of_one_topic
    message = joint_state_message(source.connections[0].name.name, 0.42)
    source.subscription.callback(message)

    source.apply()

    assert source.latest_message is None
    assert other_source.latest_message is message


def test_closing_one_reader_keeps_the_subscription_for_the_others(
    rclpy_node, two_part_sources_of_one_topic
):
    source, other_source = two_part_sources_of_one_topic
    message = joint_state_message("joint", 0.42)

    source.close()
    source.subscription.callback(message)

    assert other_source.subscription in rclpy_node.subscriptions
    assert other_source.latest_message is message
    assert source.latest_message is None


def test_closing_the_last_reader_destroys_the_subscription(
    rclpy_node, two_part_sources_of_one_topic
):
    source, other_source = two_part_sources_of_one_topic

    source.close()
    other_source.close()

    assert subscriptions_on_topic(rclpy_node, source.topic_name) == []


def test_closing_a_reader_twice_keeps_the_subscription_for_the_others(
    rclpy_node, two_part_sources_of_one_topic
):
    source, other_source = two_part_sources_of_one_topic

    source.close()
    source.close()

    assert other_source.subscription in rclpy_node.subscriptions


def test_a_reader_after_the_last_one_closed_receives_on_a_new_subscription(
    rclpy_node, two_part_sources_of_one_topic
):
    source, other_source = two_part_sources_of_one_topic
    source.close()
    other_source.close()

    new_source = PendingJointStateSynchronizer(
        world=source.world, node=rclpy_node, topic_name=source.topic_name
    )

    assert subscriptions_on_topic(rclpy_node, source.topic_name) == [
        new_source.subscription
    ]
    assert new_source.subscription is not source.subscription


def test_readers_of_different_topics_have_separate_subscriptions(
    rclpy_node, mini_world: World
):
    source = PendingJointStateSynchronizer(
        world=mini_world, node=rclpy_node, topic_name="joint_states"
    )
    other_source = PendingJointStateSynchronizer(
        world=mini_world, node=rclpy_node, topic_name="other_joint_states"
    )

    assert source.subscription is not other_source.subscription


def test_a_reader_of_another_message_type_does_not_join_the_subscription(
    rclpy_node, omni_drive_world: World
):
    """
    Joining would hand the reader messages of the wrong type, so the attempt is left to
    ROS, which rejects a second type on a topic of the same node.
    """
    joint_state_reader = PendingJointStateSynchronizer(
        world=omni_drive_world, node=rclpy_node, topic_name="shared_name"
    )

    with pytest.raises(RCLError):
        OdometrySynchronizer(
            world=omni_drive_world,
            node=rclpy_node,
            topic_name="shared_name",
            base=omni_drive_world.get_body_by_name(name="base"),
        )

    assert joint_state_reader.subscription.callback.receivers == [
        joint_state_reader.buffer_message
    ]


def test_a_reader_leaves_a_subscription_it_did_not_create_alone(
    rclpy_node, mini_world: World
):
    received_messages = []
    foreign_subscription = rclpy_node.create_subscription(
        JointState, "/joint_states", received_messages.append, 1
    )

    source = PendingJointStateSynchronizer(
        world=mini_world, node=rclpy_node, topic_name="joint_states"
    )
    source.close()

    assert source.subscription is not foreign_subscription
    assert foreign_subscription in rclpy_node.subscriptions


# %% writing the base pose


def test_the_source_of_a_base_writes_the_reported_pose_into_the_drive(
    rclpy_node, omni_drive_world: World
):
    connection = omni_drive_world.get_connection_by_name(name="root_T_base")
    expected_pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0.5, yaw=-0.25
    )
    source = SubscribedBasePoseSource(
        world=omni_drive_world,
        node=rclpy_node,
        topic_name="odom",
        base=connection.child,
    )
    source.latest_message = odometry_message(expected_pose)

    assert source.apply() is True
    assert_allclose(
        connection.origin.to_np().astype(float),
        expected_pose.to_np().astype(float),
        atol=1e-9,
    )


def test_odometry_synchronizer_writes_the_pose_into_the_drive(
    rclpy_node, omni_drive_world: World
):
    connection = omni_drive_world.get_connection_by_name(name="root_T_base")
    expected_pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1.5, y=-2.5, yaw=0.75
    )
    synchronizer = OdometrySynchronizer(
        world=omni_drive_world,
        node=rclpy_node,
        topic_name="odom",
        base=connection.child,
    )
    synchronizer.latest_message = odometry_message(expected_pose)

    assert synchronizer.apply() is True
    assert_allclose(
        connection.origin.to_np().astype(float),
        expected_pose.to_np().astype(float),
        atol=1e-9,
    )


def test_odometry_follows_a_base_moved_under_another_parent(
    rclpy_node, omni_drive_world_with_cabin: World
):
    """
    Moving the base under another parent replaces its drive, and the odometry has to
    reach the drive it has now.
    """
    world = omni_drive_world_with_cabin
    base = world.get_body_by_name(name="base")
    synchronizer = OdometrySynchronizer(
        world=world,
        node=rclpy_node,
        topic_name="odom",
        base=base,
    )
    world.move_branch(branch_root=base, new_parent=world.get_body_by_name(name="cabin"))
    reported_pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0.5, y=2.5, yaw=1.5
    )
    synchronizer.latest_message = odometry_message(reported_pose)

    assert synchronizer.apply() is True
    assert_allclose(
        base.global_transform.to_np().astype(float),
        reported_pose.to_np().astype(float),
        atol=1e-9,
    )


def test_odometry_of_a_base_moved_under_another_parent_moves_with_that_parent(
    rclpy_node, omni_drive_world_with_cabin: World
):
    """
    The odometry stays relative to where the new parent was when the base was moved
    under it, so the base rides along when that parent moves.
    """
    world = omni_drive_world_with_cabin
    base = world.get_body_by_name(name="base")
    cabin = world.get_body_by_name(name="cabin")
    synchronizer = OdometrySynchronizer(
        world=world,
        node=rclpy_node,
        topic_name="odom",
        base=base,
    )
    world.move_branch(branch_root=base, new_parent=cabin)
    root_T_cabin_on_boarding = cabin.global_transform
    cabin.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.5, y=3.0, z=4.0, reference_frame=world.root
        )
    )
    reported_pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0.5, y=2.5, yaw=1.5
    )
    synchronizer.latest_message = odometry_message(reported_pose)

    synchronizer.apply()

    expected_pose = (
        cabin.global_transform @ root_T_cabin_on_boarding.inverse() @ reported_pose
    )
    assert_allclose(
        base.global_transform.to_np().astype(float),
        expected_pose.to_np().astype(float),
        atol=1e-9,
    )


def test_odometry_of_a_base_without_a_drive_is_rejected(
    rclpy_node: Node, omni_drive_world_with_cabin: World
) -> None:
    """
    Odometry can only be written into a drive, so a base attached otherwise is refused.
    """
    with pytest.raises(BaseWithoutDriveError):
        OdometrySynchronizer(
            world=omni_drive_world_with_cabin,
            node=rclpy_node,
            topic_name="odom",
            base=omni_drive_world_with_cabin.get_body_by_name(name="cabin"),
        )


# %% writing tf into the world


def test_apply_writes_the_looked_up_transform_into_the_connection(
    rclpy_node, tracked_connection
):
    """
    The origin the synchronizer assigns has to carry the frames of the connection it
    writes to, because the setter of a 6 degree of freedom connection converts the
    transform into the parent frame and rejects one without a reference frame.
    """
    world, connection = tracked_connection
    synchronizer = TfFrameSynchronizer(world=world, node=rclpy_node)
    synchronizer.tf_wrapper = RecordedTransformLookup(
        parent_T_child=make_pose_stamped(1.0, -2.0, 0.5)
    )
    synchronizer.track(
        connection=connection, tf_parent_frame="map", tf_child_frame="odom"
    )

    wrote_something = synchronizer.apply()

    assert wrote_something
    assert_allclose(
        connection.origin,
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1.0, y=-2.0, z=0.5, reference_frame=connection.parent
        ),
        atol=1e-9,
    )


def test_apply_writes_nothing_without_a_tracked_connection(
    rclpy_node, world_with_two_bodies
):
    """
    A synchronizer that tracks nothing must report that it did not write, so the loop
    around it does not recompute the forward kinematics for no reason.
    """
    world, _, _ = world_with_two_bodies
    synchronizer = TfFrameSynchronizer(world=world, node=rclpy_node)

    assert not synchronizer.apply()


# %% rejecting connections it cannot write


def test_tracking_a_connection_twice_is_rejected(rclpy_node, tracked_connection):
    """
    A second pair of frames for the same connection would silently overwrite the first.
    """
    world, connection = tracked_connection
    synchronizer = TfFrameSynchronizer(world=world, node=rclpy_node)
    synchronizer.track(
        connection=connection, tf_parent_frame="map", tf_child_frame="odom"
    )

    with pytest.raises(AlreadyTrackedByTfFrameError):
        synchronizer.track(
            connection=connection, tf_parent_frame="map", tf_child_frame="base_link"
        )


def test_tracking_a_connection_without_six_degrees_of_freedom_is_rejected(
    rclpy_node, world_with_two_bodies
):
    """
    Only a connection with all six degrees of freedom can follow an arbitrary transform.
    """
    world, parent, child = world_with_two_bodies
    with world.modify_world():
        connection = FixedConnection(parent=parent, child=child)
        world.add_connection(connection=connection)
    synchronizer = TfFrameSynchronizer(world=world, node=rclpy_node)

    with pytest.raises(ConnectionCannotBeTrackedByTfFrameError):
        synchronizer.track(
            connection=connection, tf_parent_frame="map", tf_child_frame="odom"
        )
