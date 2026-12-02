from copy import deepcopy
from dataclasses import dataclass, field
from typing_extensions import Any

from krrood.patterns.called_positionally import called_positionally

import numpy as np
import pytest
from control_msgs.msg import MultiDOFCommand
from geometry_msgs.msg import Twist, TwistStamped
from std_msgs.msg import Float64MultiArray

from giskardpy.middleware.ros2.command_publishing import (
    DriveDeadBand,
    DriveVelocityCommandPublisher,
    Float64MultiArrayFormat,
    GroupCommandFormat,
    JointGroupVelocityCommandPublisher,
    JointMinimumVelocities,
    MinimumVelocity,
    MultiDOFCommandFormat,
    DriveCommandFormat,
    TwistFormat,
    TwistStampedFormat,
)
from giskardpy.middleware.ros2.exceptions import UnknownMinimumVelocityJointError
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from krrood_spatial_math.spatial_types import Vector3
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    ActiveConnection1DOF,
    DifferentialDrive,
    OmniDrive,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.world_entity import Body

# %% test doubles


@dataclass(kw_only=True)
class RecordingPublisher:
    """
    Stand-in for a ROS publisher that stores every published message.

    Messages are copied, so that publishers which reuse one message object across cycles
    cannot rewrite what was already recorded.
    """

    published_messages: list[Any] = field(default_factory=list)
    """
    Copies of all published messages, oldest first.
    """

    @property
    def published_message(self) -> Any | None:
        """
        The most recently published message, or ``None`` if nothing was published.
        """
        if not self.published_messages:
            return None
        return self.published_messages[-1]

    @called_positionally
    def publish(self, message: Any) -> None:
        self.published_messages.append(deepcopy(message))


@dataclass(kw_only=True)
class ConnectionSpec:
    """
    Describes a connection to be built for a publisher test.
    """

    name: str
    """
    The connection name.
    """

    velocity: float
    """
    The commanded velocity written to the world state before publishing.
    """

    multiplier: float = 1.0
    """
    Scaling between the world state value and the value of the connection.
    """


def add_joints(world: World, parent: Body, specs: list[ConnectionSpec]) -> None:
    """
    Append a chain of connections to a body and apply their commanded velocities.
    """
    connections: list[ActiveConnection1DOF] = []
    with world.modify_world():
        for index, spec in enumerate(specs):
            child = Body(name=PrefixedName(f"body_{index}"))
            connection = ScrewAxisConnection.create_with_dofs(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3.Z()
                ),
                world=world,
                parent=parent,
                child=child,
                name=PrefixedName(spec.name),
                multiplier=spec.multiplier,
            )
            world.add_connection(connection)
            connections.append(connection)
            parent = child
    for spec, connection in zip(specs, connections):
        connection.velocity = spec.velocity


def build_world_with_joints(specs: list[ConnectionSpec]) -> World:
    """
    Build a world holding a chain of connections with their commanded velocities.
    """
    world = World()
    add_joints(world, Body(name=PrefixedName("base")), specs)
    return world


def add_removable_joint(world: World, parent: Body) -> ActiveConnection1DOF:
    """
    Add a joint on a branch of its own.

    Removing it re-lays-out the world state, which shifts the state columns of every
    degree of freedom that was added afterwards.
    """
    with world.modify_world():
        connection = ScrewAxisConnection.create_with_dofs(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(axis=Vector3.Z()),
            world=world,
            parent=parent,
            child=Body(name=PrefixedName("removable_body")),
            name=PrefixedName("removable_joint"),
        )
        world.add_connection(connection)
    return connection


def remove_joint(world: World, connection: ActiveConnection1DOF) -> None:
    """
    Remove a joint, its child body and its degree of freedom from the world.
    """
    with world.modify_world():
        world.remove_connection(connection)
        world.remove_kinematic_structure_entity(connection.child)
        world.remove_degree_of_freedom(connection.raw_dof)


def build_group_publisher(
    specs: list[ConnectionSpec],
    minimum_valid_velocity: float = 0.0,
    minimum_velocity_overrides: dict[str, float] | None = None,
    command_format: GroupCommandFormat | None = None,
) -> JointGroupVelocityCommandPublisher:
    """
    Build a group publisher over a chain of freshly created connections.
    """
    return group_publisher_for(
        build_world_with_joints(specs),
        specs,
        minimum_valid_velocity,
        minimum_velocity_overrides,
        command_format,
    )


def group_publisher_for(
    world: World,
    specs: list[ConnectionSpec],
    minimum_valid_velocity: float = 0.0,
    minimum_velocity_overrides: dict[str, float] | None = None,
    command_format: GroupCommandFormat | None = None,
) -> JointGroupVelocityCommandPublisher:
    """
    Build a group publisher over connections that already exist in a world.
    """
    return JointGroupVelocityCommandPublisher(
        world=world,
        command_topic="test_cmd",
        connections=[world.get_connection_by_name(spec.name) for spec in specs],
        minimum_velocities=JointMinimumVelocities.from_magnitudes(
            default=minimum_valid_velocity, overrides=minimum_velocity_overrides
        ),
        command_format=command_format or Float64MultiArrayFormat(),
    )


def publish_group_message(controller: JointGroupVelocityCommandPublisher) -> Any:
    """
    Replace the publisher with a recorder, publish once, and return the message.
    """
    recorder = RecordingPublisher()
    controller.command_publisher = recorder
    controller.publish()
    return recorder.published_message


def stop_group_message(controller: JointGroupVelocityCommandPublisher) -> Any:
    """
    Replace the publisher with a recorder, stop the publisher, and return the message.
    """
    recorder = RecordingPublisher()
    controller.command_publisher = recorder
    controller.stop()
    return recorder.published_message


def publish_group(controller: JointGroupVelocityCommandPublisher) -> list[float]:
    """
    Replace the publisher with a recorder, publish once, and return the data.
    """
    return list(publish_group_message(controller).data)


def publish_drive(publisher: DriveVelocityCommandPublisher) -> RecordingPublisher:
    """
    Replace the publisher with a recorder and publish one twist.
    """
    recorder = RecordingPublisher()
    publisher.velocity_publisher = recorder
    publisher.publish()
    return recorder


def add_drive(
    world: World,
    parent: Body,
    drive_type: type[OmniDrive] | type[DifferentialDrive],
) -> None:
    """
    Append a drive to a body.
    """
    with world.modify_world():
        drive = drive_type.create_with_dofs(
            world=world,
            parent=parent,
            child=Body(name=PrefixedName("base_footprint")),
            name=PrefixedName("brumbrum"),
        )
        world.add_connection(drive)


def build_drive_world(
    drive_type: type[OmniDrive] | type[DifferentialDrive],
) -> World:
    """
    Build a world whose only connection is a drive.
    """
    world = World()
    add_drive(world, Body(name=PrefixedName("odom")), drive_type)
    return world


# %% minimum velocity math


def test_scalar_below_minimum_keeps_its_sign():
    minimum_velocity = MinimumVelocity(magnitude=0.03)

    assert minimum_velocity.enforce_on_scalar(velocity=0.01) == pytest.approx(0.03)
    assert minimum_velocity.enforce_on_scalar(velocity=-0.01) == pytest.approx(-0.03)


def test_scalar_at_zero_stays_zero():
    assert MinimumVelocity(magnitude=0.03).enforce_on_scalar(
        velocity=0.0
    ) == pytest.approx(0.0)


def test_scalar_above_minimum_is_unchanged():
    assert MinimumVelocity(magnitude=0.03).enforce_on_scalar(
        velocity=0.1
    ) == pytest.approx(0.1)


def test_zero_magnitude_disables_raising():
    assert MinimumVelocity().enforce_on_scalar(velocity=0.001) == pytest.approx(0.001)
    assert MinimumVelocity().enforce_on_vector(
        velocities=[0.001, 0.001]
    ) == pytest.approx([0.001, 0.001])


def test_vector_below_minimum_is_scaled_to_the_minimum_norm():
    raised = MinimumVelocity(magnitude=0.05).enforce_on_vector(velocities=[0.02, 0.02])

    assert raised[0] == pytest.approx(raised[1])
    assert np.linalg.norm(raised) == pytest.approx(0.05)


def test_vector_below_minimum_keeps_its_direction():
    raised = MinimumVelocity(magnitude=0.05).enforce_on_vector(velocities=[0.03, -0.01])

    assert raised[0] / raised[1] == pytest.approx(0.03 / -0.01)


def test_single_element_vector_matches_the_scalar_case():
    minimum_velocity = MinimumVelocity(magnitude=0.05)

    assert minimum_velocity.enforce_on_vector(velocities=[-0.01]) == pytest.approx(
        [minimum_velocity.enforce_on_scalar(velocity=-0.01)]
    )


def test_vector_above_minimum_is_unchanged():
    assert MinimumVelocity(magnitude=0.05).enforce_on_vector(
        velocities=[0.3, 0.4]
    ) == pytest.approx([0.3, 0.4])


def test_zero_vector_stays_zero():
    assert MinimumVelocity(magnitude=0.05).enforce_on_vector(
        velocities=[0.0, 0.0]
    ) == pytest.approx([0.0, 0.0])


# %% joint group publisher


def test_publishes_one_value_per_connection(init_background_node):
    specs = [
        ConnectionSpec(name="joint_a", velocity=0.1),
        ConnectionSpec(name="joint_b", velocity=0.2),
        ConnectionSpec(name="joint_c", velocity=0.3),
    ]
    controller = build_group_publisher(specs)

    data = publish_group(controller)

    assert len(data) == len(specs)


def test_below_threshold_velocity_is_raised_to_minimum(init_background_node):
    specs = [
        ConnectionSpec(name="slow_positive", velocity=0.01),
        ConnectionSpec(name="slow_negative", velocity=-0.01),
    ]
    controller = build_group_publisher(specs, minimum_valid_velocity=0.03)

    data = publish_group(controller)

    assert data[0] == pytest.approx(0.03)
    assert data[1] == pytest.approx(-0.03)


def test_default_minimum_valid_velocity_does_not_clamp(init_background_node):
    specs = [
        ConnectionSpec(name="slow_positive", velocity=0.01),
        ConnectionSpec(name="slow_negative", velocity=-0.01),
    ]
    controller = build_group_publisher(specs)

    data = publish_group(controller)

    assert data[0] == pytest.approx(0.01)
    assert data[1] == pytest.approx(-0.01)


def test_velocities_outside_threshold_are_unchanged(init_background_node):
    specs = [
        ConnectionSpec(name="fast", velocity=0.1),
        ConnectionSpec(name="stopped", velocity=0.0),
    ]
    controller = build_group_publisher(specs)

    data = publish_group(controller)

    assert data[0] == pytest.approx(0.1)
    assert data[1] == pytest.approx(0.0)


def test_joint_with_zero_override_is_not_raised(init_background_node):
    specs = [
        ConnectionSpec(name="exempt_joint", velocity=0.01),
        ConnectionSpec(name="clamped_joint", velocity=0.01),
    ]
    controller = build_group_publisher(
        specs,
        minimum_valid_velocity=0.03,
        minimum_velocity_overrides={"exempt_joint": 0.0},
    )

    data = publish_group(controller)

    assert data[0] == pytest.approx(0.01)
    assert data[1] == pytest.approx(0.03)


def test_joint_override_replaces_the_default_minimum(init_background_node):
    specs = [
        ConnectionSpec(name="stiff_joint", velocity=0.01),
        ConnectionSpec(name="clamped_joint", velocity=0.01),
    ]
    controller = build_group_publisher(
        specs,
        minimum_valid_velocity=0.03,
        minimum_velocity_overrides={"stiff_joint": 0.1},
    )

    data = publish_group(controller)

    assert data[0] == pytest.approx(0.1)
    assert data[1] == pytest.approx(0.03)


def test_group_publisher_follows_its_joints_through_a_model_change(
    init_background_node,
):
    specs = [
        ConnectionSpec(name="joint_a", velocity=0.1),
        ConnectionSpec(name="joint_b", velocity=0.2),
    ]
    world = World()
    base = Body(name=PrefixedName("base"))
    removable = add_removable_joint(world, base)
    add_joints(world, base, specs)
    controller = group_publisher_for(world, specs)
    commanded_dofs = [world.get_connection_by_name(spec.name).raw_dof for spec in specs]
    columns_before = world.state.column_indices(commanded_dofs)
    publish_group(controller)

    remove_joint(world, removable)

    assert world.state.column_indices(commanded_dofs) != columns_before
    assert publish_group(controller) == pytest.approx([0.1, 0.2])


def test_group_publisher_publishes_the_velocities_of_the_current_cycle(
    init_background_node,
):
    specs = [ConnectionSpec(name="joint_a", velocity=0.1)]
    world = build_world_with_joints(specs)
    controller = group_publisher_for(world, specs)
    recorder = RecordingPublisher()
    controller.command_publisher = recorder

    controller.publish()
    world.get_connection_by_name("joint_a").velocity = 0.4
    controller.publish()

    recorded = [list(message.data) for message in recorder.published_messages]
    assert recorded[0] == pytest.approx([0.1])
    assert recorded[1] == pytest.approx([0.4])


# %% group command message formats


def test_default_format_publishes_a_float64_multi_array(init_background_node):
    controller = build_group_publisher([ConnectionSpec(name="joint_a", velocity=0.1)])

    message = publish_group_message(controller)

    assert isinstance(message, Float64MultiArray)
    assert list(message.data) == pytest.approx([0.1])


def test_multi_dof_format_publishes_the_velocities_as_values(init_background_node):
    specs = [
        ConnectionSpec(name="joint_a", velocity=0.1),
        ConnectionSpec(name="joint_b", velocity=0.2),
    ]
    controller = build_group_publisher(specs, command_format=MultiDOFCommandFormat())

    message = publish_group_message(controller)

    assert isinstance(message, MultiDOFCommand)
    assert list(message.values) == pytest.approx([0.1, 0.2])


def test_multi_dof_format_leaves_the_degree_of_freedom_names_empty(
    init_background_node,
):
    specs = [ConnectionSpec(name="joint_a", velocity=0.1)]
    controller = build_group_publisher(specs, command_format=MultiDOFCommandFormat())

    assert list(publish_group_message(controller).dof_names) == []


def test_minimum_velocity_is_raised_in_every_message_format(init_background_node):
    specs = [ConnectionSpec(name="slow_positive", velocity=0.01)]
    controller = build_group_publisher(
        specs, minimum_valid_velocity=0.03, command_format=MultiDOFCommandFormat()
    )

    assert list(publish_group_message(controller).values) == pytest.approx([0.03])


def test_stopping_publishes_zero_velocities_in_the_default_format(init_background_node):
    specs = [
        ConnectionSpec(name="joint_a", velocity=0.1),
        ConnectionSpec(name="joint_b", velocity=0.2),
    ]
    controller = build_group_publisher(specs)

    message = stop_group_message(controller)

    assert isinstance(message, Float64MultiArray)
    assert list(message.data) == pytest.approx([0.0, 0.0])


def test_stopping_publishes_zero_velocities_in_the_configured_format(
    init_background_node,
):
    specs = [
        ConnectionSpec(name="joint_a", velocity=0.1),
        ConnectionSpec(name="joint_b", velocity=0.2),
    ]
    controller = build_group_publisher(specs, command_format=MultiDOFCommandFormat())

    message = stop_group_message(controller)

    assert isinstance(message, MultiDOFCommand)
    assert list(message.values) == pytest.approx([0.0, 0.0])


# %% minimum velocity overrides that apply to nothing


def test_an_override_of_an_uncommanded_joint_is_rejected(init_background_node):
    """
    An override that matches no commanded joint would silently do nothing, which reads
    like the joint is exempt while the hardware still receives the default minimum.
    """
    specs = [ConnectionSpec(name="joint_a", velocity=0.01)]

    with pytest.raises(UnknownMinimumVelocityJointError):
        build_group_publisher(
            specs,
            minimum_valid_velocity=0.03,
            minimum_velocity_overrides={"typo_joint": 0.0},
        )


def test_the_rejected_override_names_the_joint_it_could_not_find(init_background_node):
    specs = [ConnectionSpec(name="joint_a", velocity=0.01)]

    with pytest.raises(UnknownMinimumVelocityJointError) as rejection:
        build_group_publisher(specs, minimum_velocity_overrides={"typo_joint": 0.0})

    assert rejection.value.joint_name == "typo_joint"


def test_overrides_of_commanded_joints_are_accepted(init_background_node):
    specs = [
        ConnectionSpec(name="joint_a", velocity=0.01),
        ConnectionSpec(name="joint_b", velocity=0.01),
    ]

    controller = build_group_publisher(
        specs,
        minimum_valid_velocity=0.03,
        minimum_velocity_overrides={"joint_a": 0.0, "joint_b": 0.1},
    )

    assert publish_group(controller) == pytest.approx([0.01, 0.1])


# %% drive publisher


def build_drive_publisher(
    world: World,
    minimum_linear_velocity: float = 0.0,
    minimum_angular_velocity: float = 0.0,
    command_format: DriveCommandFormat | None = None,
    dead_band: DriveDeadBand | None = None,
) -> DriveVelocityCommandPublisher:
    """
    Build a drive publisher for the only drive of the world.
    """
    return DriveVelocityCommandPublisher(
        world=world,
        command_topic="/cmd_vel",
        connection=world.get_connection_by_name("brumbrum"),
        minimum_linear_velocity=MinimumVelocity(magnitude=minimum_linear_velocity),
        minimum_angular_velocity=MinimumVelocity(magnitude=minimum_angular_velocity),
        command_format=command_format or TwistFormat(),
        dead_band=dead_band or DriveDeadBand(),
    )


def test_slow_drive_command_is_raised_without_turning(init_background_node):
    world = build_drive_world(OmniDrive)
    drive = world.get_connection_by_name("brumbrum")
    world.state[drive.x_velocity.id].velocity = 0.02
    world.state[drive.y_velocity.id].velocity = 0.02
    publisher = build_drive_publisher(world, minimum_linear_velocity=0.05)

    command = publish_drive(publisher).published_message

    assert command.linear.x == pytest.approx(command.linear.y)
    assert np.linalg.norm([command.linear.x, command.linear.y]) == pytest.approx(0.05)


def test_linear_and_angular_minimums_are_independent(init_background_node):
    world = build_drive_world(OmniDrive)
    drive = world.get_connection_by_name("brumbrum")
    world.state[drive.x_velocity.id].velocity = 0.5
    world.state[drive.yaw.id].velocity = 0.01
    publisher = build_drive_publisher(
        world, minimum_linear_velocity=0.05, minimum_angular_velocity=0.03
    )

    command = publish_drive(publisher).published_message

    assert command.linear.x == pytest.approx(0.5)
    assert command.angular.z == pytest.approx(0.03)


def test_drive_at_rest_stays_at_rest(init_background_node):
    world = build_drive_world(OmniDrive)
    publisher = build_drive_publisher(
        world, minimum_linear_velocity=0.05, minimum_angular_velocity=0.03
    )

    command = publish_drive(publisher).published_message

    assert command.linear.x == pytest.approx(0.0)
    assert command.linear.y == pytest.approx(0.0)
    assert command.angular.z == pytest.approx(0.0)


def test_drive_without_minimums_publishes_unchanged_velocities(init_background_node):
    world = build_drive_world(OmniDrive)
    drive = world.get_connection_by_name("brumbrum")
    world.state[drive.x_velocity.id].velocity = 0.001
    world.state[drive.yaw.id].velocity = 0.002
    publisher = build_drive_publisher(world)

    command = publish_drive(publisher).published_message

    assert command.linear.x == pytest.approx(0.001)
    assert command.angular.z == pytest.approx(0.002)


# %% drive dead band


def drive_command_with_dead_band(
    *, x_velocity: float, y_velocity: float, yaw_velocity: float
) -> Twist:
    """
    :return: The twist an omnidirectional drive publishes for the given velocities,
        with a dead band of 5 mm/s and 10 mrad/s.
    """
    world = build_drive_world(OmniDrive)
    drive = world.get_connection_by_name("brumbrum")
    world.state[drive.x_velocity.id].velocity = x_velocity
    world.state[drive.y_velocity.id].velocity = y_velocity
    world.state[drive.yaw.id].velocity = yaw_velocity
    publisher = build_drive_publisher(
        world,
        dead_band=DriveDeadBand(linear_velocity=0.005, angular_velocity=0.01),
    )
    return publish_drive(publisher).published_message


def test_a_drive_command_inside_the_dead_band_is_sent_as_standing_still(
    init_background_node,
):
    command = drive_command_with_dead_band(
        x_velocity=0.002, y_velocity=-0.003, yaw_velocity=0.001
    )

    assert (command.linear.x, command.linear.y, command.angular.z) == (0.0, 0.0, 0.0)


def test_a_slow_translation_with_a_turn_outside_the_dead_band_is_sent_unchanged(
    init_background_node,
):
    command = drive_command_with_dead_band(
        x_velocity=0.002, y_velocity=-0.003, yaw_velocity=0.2
    )

    assert (command.linear.x, command.linear.y, command.angular.z) == pytest.approx(
        (0.002, -0.003, 0.2)
    )


def test_a_slow_turn_with_a_translation_outside_the_dead_band_is_sent_unchanged(
    init_background_node,
):
    command = drive_command_with_dead_band(
        x_velocity=0.02, y_velocity=0.0, yaw_velocity=0.001
    )

    assert (command.linear.x, command.linear.y, command.angular.z) == pytest.approx(
        (0.02, 0.0, 0.001)
    )


# %% drive command message formats


def test_default_drive_format_publishes_a_twist(init_background_node):
    world = build_drive_world(OmniDrive)
    drive = world.get_connection_by_name("brumbrum")
    world.state[drive.x_velocity.id].velocity = 0.3

    command = publish_drive(build_drive_publisher(world)).published_message

    assert isinstance(command, Twist)
    assert command.linear.x == pytest.approx(0.3)


def test_stamped_drive_format_publishes_the_twist_in_the_frame_the_drive_moves(
    init_background_node,
):
    world = build_drive_world(OmniDrive)
    drive = world.get_connection_by_name("brumbrum")
    world.state[drive.x_velocity.id].velocity = 0.3
    world.state[drive.yaw.id].velocity = 0.4
    publisher = build_drive_publisher(world, command_format=TwistStampedFormat())

    command = publish_drive(publisher).published_message

    assert isinstance(command, TwistStamped)
    assert command.header.frame_id == drive.child.name.name
    assert command.twist.linear.x == pytest.approx(0.3)
    assert command.twist.angular.z == pytest.approx(0.4)


def test_stopping_publishes_a_zero_twist_in_the_configured_drive_format(
    init_background_node,
):
    world = build_drive_world(OmniDrive)
    drive = world.get_connection_by_name("brumbrum")
    world.state[drive.x_velocity.id].velocity = 0.3
    publisher = build_drive_publisher(world, command_format=TwistStampedFormat())
    recorder = RecordingPublisher()
    publisher.velocity_publisher = recorder

    publisher.stop()

    assert isinstance(recorder.published_message, TwistStamped)
    assert recorder.published_message.twist == Twist()


# %% drive publisher and model changes


def test_drive_publisher_follows_its_dofs_through_a_model_change(init_background_node):
    world = World()
    odom = Body(name=PrefixedName("odom"))
    removable = add_removable_joint(world, odom)
    add_drive(world, odom, OmniDrive)
    drive = world.get_connection_by_name("brumbrum")
    world.state[drive.x_velocity.id].velocity = 0.3
    world.state[drive.yaw.id].velocity = 0.4
    publisher = build_drive_publisher(world)
    columns_before = world.state.column_indices([drive.x_velocity, drive.yaw])
    publish_drive(publisher)

    remove_joint(world, removable)

    assert world.state.column_indices([drive.x_velocity, drive.yaw]) != columns_before
    command = publish_drive(publisher).published_message
    assert command.linear.x == pytest.approx(0.3)
    assert command.angular.z == pytest.approx(0.4)


def test_drive_publisher_publishes_the_velocities_of_the_current_cycle(
    init_background_node,
):
    world = build_drive_world(OmniDrive)
    drive = world.get_connection_by_name("brumbrum")
    world.state[drive.x_velocity.id].velocity = 0.3
    publisher = build_drive_publisher(world)
    recorder = RecordingPublisher()
    publisher.velocity_publisher = recorder

    publisher.publish()
    world.state[drive.x_velocity.id].velocity = 0.6
    publisher.publish()

    assert [
        message.linear.x for message in recorder.published_messages
    ] == pytest.approx([0.3, 0.6])


def test_differential_drive_is_raised_along_x_only(init_background_node):
    world = build_drive_world(DifferentialDrive)
    drive = world.get_connection_by_name("brumbrum")
    world.state[drive.x_velocity.id].velocity = -0.01
    publisher = build_drive_publisher(world, minimum_linear_velocity=0.05)

    command = publish_drive(publisher).published_message

    assert command.linear.x == pytest.approx(-0.05)
    assert command.linear.y == pytest.approx(0.0)
