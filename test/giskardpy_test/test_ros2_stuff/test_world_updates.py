"""
Tests of which world updates Giskard and its clients apply, when, and how they tell what
the other side caught up with.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import timedelta
from typing_extensions import Any

import pytest

from cramph.executor import NoPacing
from semantic_digital_twin.adapters.ros import background_node
from giskardpy.middleware.ros2.command_publishing import CommandPublisher
from giskardpy.middleware.ros2.client_presence import ClientWatchdog, HeartbeatPresence
from giskardpy.middleware.ros2.control_loop import ControlLoop
from giskardpy.middleware.ros2.exceptions import (
    GiskardWorldUpdateNotReceivedError,
    WorldModelModifiedDuringMotionError,
)
from giskardpy.middleware.ros2.feedback_publisher import ActionFeedbackPublisher
from giskardpy.middleware.ros2.cycle_counter import CycleCounter
from semantic_digital_twin.input_synchronization import WorldStateInputs
from giskardpy.middleware.ros2.world_updates import (
    ClientWorldUpdates,
    IncomingWorldUpdates,
    OutgoingWorldUpdates,
)
from giskardpy.motion_statechart.graph_node import EndMotion
from cramph.monitors import CountSimulationTimeSeconds
from cramph.statechart import Statechart
from giskardpy.qp.qp_controller_config import QPControllerConfig
from krrood.adapters.json_serializer import to_json
from krrood_synchronization.messages import MessageOrigin, Sender, StreamPosition
from semantic_digital_twin.adapters.ros.world_synchronizer import WorldSynchronizer
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from krrood_spatial_math.spatial_types import Vector3Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.world_entity import Body
from giskardpy.motion_control import MotionControl
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor

from .test_motion_server import (
    giskard_node_states_publisher,
    giskard_statechart_synchronizer,
)

# %% mimics of the synchronizers


@dataclass(kw_only=True)
class BufferingSynchronizerMimic:
    """
    Stands in for a synchronizer that buffers what it receives.
    """

    buffered_model_modification: bool = False
    """
    Whether a model modification is waiting in the buffer.
    """

    applied_state_update_batches: int = 0
    """
    How often the buffer was drained up to the next model modification.
    """

    applied_message_batches: int = 0
    """
    How often the whole buffer was applied.
    """

    caught_up: bool = False
    """
    The answer this mimic gives about every position it is asked about.
    """

    asked_about_positions: list[StreamPosition] = field(default_factory=list)
    """
    Every position this mimic was asked about.
    """

    @property
    def has_buffered_model_modification(self) -> bool:
        return self.buffered_model_modification

    def apply_missed_state_updates(self) -> None:
        self.applied_state_update_batches += 1

    def apply_missed_messages(self) -> None:
        self.applied_message_batches += 1
        self.buffered_model_modification = False

    def has_applied(self, *, position: StreamPosition) -> bool:
        """
        Remember the position it was asked about.

        :return: The answer the mimic was configured with.
        """
        self.asked_about_positions.append(position)
        return self.caught_up


@dataclass(kw_only=True)
class PublishingSynchronizerMimic:
    """
    Stands in for the synchronizer of a client: it publishes the changes of that world
    and reports how far it caught up with another publisher.
    """

    published_sequence_number: int = 0
    """
    Position of the change this world published last.
    """

    origin: MessageOrigin = field(
        default_factory=lambda: MessageOrigin(
            sender=Sender(node_name="client", process_id=0)
        )
    )
    """
    The publisher the positions of this world belong to.
    """

    applied_sequence_number: int = 0
    """
    The position this world caught up with, for every publisher it is asked about.
    """

    @property
    def latest_published_position(self) -> StreamPosition:
        return StreamPosition(
            origin=self.origin, sequence_number=self.published_sequence_number
        )

    def has_applied(self, *, position: StreamPosition) -> bool:
        """
        :return: Whether ``position`` is not after the position this world caught up with,
            whatever its publisher.
        """
        return self.applied_sequence_number >= position.sequence_number


@dataclass(kw_only=True)
class ReloadingSynchronizerMimic:
    """
    Stands in for a synchronizer that remembers a request to replace the whole world.
    """

    pending_reload: bool = False
    """
    Whether a reload is waiting to be applied.
    """

    applied_reloads: int = 0
    """
    How often a pending reload was applied.
    """

    @property
    def has_pending_reload(self) -> bool:
        return self.pending_reload

    def apply_pending_reload(self) -> None:
        if not self.pending_reload:
            return
        self.applied_reloads += 1
        self.pending_reload = False


# %% what may be applied and when


class TestPendingModelChange:
    """
    Both a modification of the model and a request to replace it are changes of the
    structure of the world, so a motion compiled against that structure has to end
    before either can be applied.
    """

    def test_a_buffered_modification_is_a_pending_model_change(self):
        world_synchronizer = BufferingSynchronizerMimic(
            buffered_model_modification=True
        )
        world_updates = IncomingWorldUpdates(world_synchronizer=world_synchronizer)

        assert world_updates.has_pending_model_change

    def test_a_pending_reload_is_a_pending_model_change(self):
        world_updates = IncomingWorldUpdates(
            world_synchronizer=BufferingSynchronizerMimic(),
            model_reload_synchronizer=ReloadingSynchronizerMimic(pending_reload=True),
        )

        assert world_updates.has_pending_model_change

    def test_nothing_is_pending_without_a_reload_synchronizer(self):
        world_updates = IncomingWorldUpdates(
            world_synchronizer=BufferingSynchronizerMimic()
        )

        assert not world_updates.has_pending_model_change

    def test_applying_everything_also_applies_a_pending_reload(self):
        reload_synchronizer = ReloadingSynchronizerMimic(pending_reload=True)
        world_updates = IncomingWorldUpdates(
            world_synchronizer=BufferingSynchronizerMimic(),
            model_reload_synchronizer=reload_synchronizer,
        )

        world_updates.apply_all()

        assert reload_synchronizer.applied_reloads == 1
        assert not world_updates.has_pending_model_change

    def test_applying_everything_works_without_a_reload_synchronizer(self):
        world_synchronizer = BufferingSynchronizerMimic(
            buffered_model_modification=True
        )
        world_updates = IncomingWorldUpdates(world_synchronizer=world_synchronizer)

        world_updates.apply_all()

        assert world_synchronizer.applied_message_batches == 1


# %% catching up with another process


class TestCatchingUp:
    """
    Whoever waits for a change of another process asks the world updates, so it has to
    pass the question on to the synchronizer that received it.
    """

    def test_the_position_to_catch_up_with_reaches_the_synchronizer(self):
        """
        The world updates ask the synchronizer that received the change.
        """
        world_synchronizer = BufferingSynchronizerMimic(caught_up=True)
        world_updates = IncomingWorldUpdates(world_synchronizer=world_synchronizer)
        position = StreamPosition(
            origin=MessageOrigin(sender=Sender(node_name="publisher", process_id=1)),
            sequence_number=7,
        )

        assert world_updates.has_applied(position=position)
        assert world_synchronizer.asked_about_positions == [position]

    def test_a_position_that_was_not_reached_is_reported_as_such(self):
        """
        A change the synchronizer did not apply yet is not reported as applied.
        """
        world_updates = IncomingWorldUpdates(
            world_synchronizer=BufferingSynchronizerMimic(caught_up=False)
        )

        assert not world_updates.has_applied(
            position=StreamPosition(
                origin=MessageOrigin(
                    sender=Sender(node_name="publisher", process_id=1)
                ),
                sequence_number=7,
            )
        )


# %% the world of a client around a goal


class TestClientWorldUpdates:
    """
    A goal is built against a world the client may just have changed, and running it
    changes that world again, so both sides are told what to catch up with.
    """

    def test_a_world_that_published_nothing_requires_nothing(self):
        world_updates = ClientWorldUpdates(
            world_synchronizer=PublishingSynchronizerMimic()
        )

        assert world_updates.required_position() is None

    def test_a_goal_requires_the_last_change_of_this_world(self):
        synchronizer = PublishingSynchronizerMimic(published_sequence_number=4)
        world_updates = ClientWorldUpdates(world_synchronizer=synchronizer)

        assert world_updates.required_position() == StreamPosition(
            origin=synchronizer.origin, sequence_number=4
        )

    def test_a_result_without_changes_is_not_waited_for(self):
        world_updates = ClientWorldUpdates(
            world_synchronizer=PublishingSynchronizerMimic(), timeout=timedelta(0)
        )

        world_updates.wait_for_the_changes_of_a_goal(result={})

    def test_the_changes_of_a_goal_are_waited_for(self):
        """
        Waiting for the changes of a goal ends once the position its result reports was
        applied.
        """
        synchronizer = PublishingSynchronizerMimic(applied_sequence_number=9)
        world_updates = ClientWorldUpdates(
            world_synchronizer=synchronizer,
            timeout=timedelta(0),
            poll_interval=timedelta(0),
        )

        world_updates.wait_for_the_changes_of_a_goal(
            result={
                "published_position": to_json(
                    StreamPosition(
                        origin=MessageOrigin(
                            sender=Sender(node_name="giskard", process_id=1)
                        ),
                        sequence_number=9,
                    )
                )
            }
        )

    def test_changes_that_never_arrive_are_reported(self):
        """
        A reported change that is not applied within the timeout is raised, naming the
        position that was awaited.
        """
        world_updates = ClientWorldUpdates(
            world_synchronizer=PublishingSynchronizerMimic(applied_sequence_number=8),
            timeout=timedelta(seconds=0.05),
            poll_interval=timedelta(seconds=0.01),
        )

        with pytest.raises(GiskardWorldUpdateNotReceivedError) as raised:
            world_updates.wait_for_the_changes_of_a_goal(
                result={
                    "published_position": to_json(
                        StreamPosition(
                            origin=MessageOrigin(
                                sender=Sender(node_name="giskard", process_id=1)
                            ),
                            sequence_number=9,
                        )
                    )
                }
            )

        assert raised.value.awaited_sequence_number == 9


# %% against a real synchronizer


@dataclass(kw_only=True)
class GoalQueueStub:
    """
    Stands in for the action server of a control loop that is never canceled.
    """

    action_name: str = "world_updates"
    """
    Name reported in cancel exceptions.
    """

    goal_id: int = 0
    """
    Id of the running goal.
    """

    feedback_messages: list[Any] = field(default_factory=list)
    """
    Every feedback message that was published.
    """

    def is_cancel_requested(self) -> bool:
        return False

    def send_feedback(self, *, message: Any) -> None:
        self.feedback_messages.append(message)


@dataclass(kw_only=True)
class ControlLoopFixture:
    """
    A control loop running on a world that a second process publishes updates to.
    """

    control_loop: ControlLoop
    controlled_world: World
    controlled_synchronizer: WorldSynchronizer
    remote_world: World
    remote_synchronizer: WorldSynchronizer
    world_updates: IncomingWorldUpdates

    @property
    def moving_connection(self) -> ScrewAxisConnection:
        """
        The connection whose position both worlds share.
        """
        return [
            connection
            for connection in self.controlled_world.get_connections_by_type(
                connection_type=ScrewAxisConnection
            )
            if connection.behaves_like_a_prismatic_connection
        ][0]

    def wait_until_buffered(self, *, count: int) -> bool:
        deadline = time.time() + 5.0
        while time.time() < deadline:
            if len(self.controlled_synchronizer.missed_messages) >= count:
                return True
            time.sleep(0.02)
        return False

    def close(self) -> None:
        self.controlled_synchronizer.close()
        self.remote_synchronizer.close()


def add_moving_connection(world: World) -> None:
    """
    Add a single prismatic connection between two bodies to the given world.

    The degree of freedom is limited because the compiled motion statechart needs
    velocity limits to decide whether the world has settled.
    """
    with world.modify_world():
        parent_body = Body(name=PrefixedName(name="parent"))
        child_body = Body(name=PrefixedName(name="child"))
        world.add_body(body=parent_body)
        world.add_body(body=child_body)
        world.add_connection(
            connection=ScrewAxisConnection.create_with_dofs(
                screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                    axis=Vector3Dimensional.X()
                ),
                world=world,
                parent=parent_body,
                child=child_body,
                dof_limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                    lower_position=-1.0, upper_position=1.0, maximum_speed=1.0
                ),
            )
        )


@pytest.fixture()
def control_loop(init_background_node) -> ControlLoopFixture:
    """
    :return: A control loop running a motion goal in a world that follows a remote
        world and defers the updates it receives from it.
    """
    controlled_world = World(name="controlled")
    remote_world = World(name="remote")
    controlled_synchronizer = WorldSynchronizer(
        node=background_node.get_node(), _world=controlled_world
    )
    remote_synchronizer = WorldSynchronizer(
        node=background_node.get_node(), _world=remote_world
    )
    time.sleep(0.3)

    # Build the structure on one side and let it propagate, so both worlds refer to the
    # same entities; the delta protocol cannot bridge two independently built worlds.
    add_moving_connection(remote_world)
    deadline = time.time() + 5.0
    while (
        len(controlled_world.kinematic_structure_entities) < 2
        and time.time() < deadline
    ):
        time.sleep(0.02)
    assert len(controlled_world.kinematic_structure_entities) == 2
    controlled_synchronizer.defer_incoming_updates = True

    executor = StatechartExecutor(
        context=StatechartContext(world=controlled_world),
        pacer=NoPacing(),
        extensions=[
            MotionControl(
                qp_controller_config=QPControllerConfig.create_with_simulation_defaults()
            )
        ],
    )
    motion_statechart = Statechart(context=StatechartContext(world=controlled_world))
    motion_statechart.add_node(
        node=(counter := CountSimulationTimeSeconds(seconds=1000.0))
    )
    motion_statechart.add_node(node=EndMotion.when_true(node=counter))
    executor.compile(
        statechart=Statechart.from_json(
            data=json.loads(json.dumps(motion_statechart.to_json())),
            context=executor.context,
        )
    )
    action_server = GoalQueueStub()
    world_updates = IncomingWorldUpdates(world_synchronizer=controlled_synchronizer)
    fixture = ControlLoopFixture(
        control_loop=ControlLoop(
            executor=executor,
            action_server=action_server,
            client_watchdog=ClientWatchdog(
                presence=HeartbeatPresence(node=background_node.get_node())
            ),
            feedback_publisher=ActionFeedbackPublisher(
                executor=executor,
                action_server=action_server,
                outgoing_world_updates=OutgoingWorldUpdates(
                    world_synchronizer=controlled_synchronizer
                ),
                node_states_publisher=giskard_node_states_publisher(),
                statechart_synchronizer=giskard_statechart_synchronizer(),
            ),
            inputs=WorldStateInputs(world=controlled_world),
            cycle_counter=CycleCounter(),
            world_updates=world_updates,
        ),
        controlled_world=controlled_world,
        controlled_synchronizer=controlled_synchronizer,
        remote_world=remote_world,
        remote_synchronizer=remote_synchronizer,
        world_updates=world_updates,
    )
    yield fixture
    fixture.close()


class TestRealWorldUpdatesDuringAMotion:
    """
    Against a real synchronizer: the world a motion was compiled against only changes
    where the control loop allows it to.
    """

    def test_a_state_update_reaches_the_running_motion(
        self, *, control_loop: ControlLoopFixture
    ):
        remote_connection = [
            connection
            for connection in control_loop.remote_world.get_connections_by_type(
                connection_type=ScrewAxisConnection
            )
            if connection.behaves_like_a_prismatic_connection
        ][0]
        control_loop.remote_world.state[remote_connection.dof.id].position = 0.42
        control_loop.remote_world.notify_state_change()
        assert control_loop.wait_until_buffered(count=1)

        control_loop.control_loop.run_cycle()

        assert control_loop.moving_connection.position == pytest.approx(
            0.42, abs=1e-9
        ), "the state of the other process never reached the running motion"

    def test_a_world_that_is_being_modified_terminates_the_motion(
        self, *, control_loop: ControlLoopFixture
    ):
        """
        An open modification is a model change that already started, so the motion has
        to end for the same reason as for one that is still waiting in the buffer.
        """
        with control_loop.controlled_world.modify_world():
            with pytest.raises(WorldModelModifiedDuringMotionError):
                control_loop.control_loop.run_cycle()

    def test_a_model_modification_terminates_the_motion_before_it_is_applied(
        self, *, control_loop: ControlLoopFixture
    ):
        """
        The modification must still be unapplied when the motion ends: the motion
        statechart and the quadratic program were compiled against the old structure.
        """
        with control_loop.remote_world.modify_world():
            late_body = Body(name=PrefixedName(name="late_body"))
            control_loop.remote_world.add_body(body=late_body)
            control_loop.remote_world.add_connection(
                connection=FixedConnection(
                    parent=control_loop.remote_world.root, child=late_body
                )
            )
        assert control_loop.wait_until_buffered(count=1)
        entities_before = len(
            control_loop.controlled_world.kinematic_structure_entities
        )

        with pytest.raises(WorldModelModifiedDuringMotionError):
            control_loop.control_loop.run()

        assert (
            len(control_loop.controlled_world.kinematic_structure_entities)
            == entities_before
        ), "the model was modified under the running motion"

        control_loop.world_updates.apply_all()

        assert (
            len(control_loop.controlled_world.kinematic_structure_entities)
            == entities_before + 1
        )


# %% a model change the motion makes itself


@dataclass(kw_only=True)
class CommandPublisherRecordingCalls(CommandPublisher):
    """
    Stands in for a publisher to the robot, recording which of its methods ran, in
    order.
    """

    calls: list[str] = field(default_factory=list)
    """
    The methods that ran, each by its name.
    """

    def publish(self) -> None:
        self.calls.append(self.publish.__name__)

    def stop(self) -> None:
        self.calls.append(self.stop.__name__)


@pytest.fixture()
def local_control_loop(init_background_node) -> ControlLoop:
    """
    :return: A control loop running a long motion on a world no other process updates.
    """
    world = World(name="local")
    add_moving_connection(world)
    executor = StatechartExecutor(
        context=StatechartContext(world=world),
        pacer=NoPacing(),
        extensions=[
            MotionControl(
                qp_controller_config=QPControllerConfig.create_with_simulation_defaults()
            )
        ],
    )
    motion_statechart = Statechart(context=executor.context)
    motion_statechart.add_node(
        node=(counter := CountSimulationTimeSeconds(seconds=1000.0))
    )
    motion_statechart.add_node(node=EndMotion.when_true(node=counter))
    executor.compile(statechart=motion_statechart)
    action_server = GoalQueueStub()
    return ControlLoop(
        executor=executor,
        action_server=action_server,
        client_watchdog=ClientWatchdog(
            presence=HeartbeatPresence(node=background_node.get_node())
        ),
        feedback_publisher=ActionFeedbackPublisher(
            executor=executor,
            action_server=action_server,
            outgoing_world_updates=OutgoingWorldUpdates(
                world_synchronizer=PublishingSynchronizerMimic()
            ),
            node_states_publisher=giskard_node_states_publisher(),
            statechart_synchronizer=giskard_statechart_synchronizer(),
        ),
        inputs=WorldStateInputs(world=world),
        cycle_counter=CycleCounter(),
        world_updates=IncomingWorldUpdates(
            world_synchronizer=BufferingSynchronizerMimic()
        ),
    )


class TestModelChangesOfTheMotionItself:
    def test_commands_keep_being_published_while_the_motion_is_built_again(
        self, *, local_control_loop: ControlLoop
    ) -> None:
        """
        The controller slows the robot down while the motion statechart is built again
        after the motion changed the model, so the command publishers are not stopped
        and a command is published in that cycle too.
        """
        publisher = CommandPublisherRecordingCalls()
        local_control_loop.command_publishers.append(publisher)
        world = local_control_loop.world
        with world.modify_world():
            carried_body = Body(name=PrefixedName(name="carried_body"))
            world.add_body(body=carried_body)
            world.add_connection(
                connection=FixedConnection(parent=world.root, child=carried_body)
            )

        local_control_loop.run_cycle()

        assert publisher.calls == [CommandPublisherRecordingCalls.publish.__name__]
