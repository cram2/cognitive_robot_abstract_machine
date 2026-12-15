"""
Tests of the motion life cycle of :class:`MotionServer`: the goals of its action and the
statecharts its peers offer.
"""

from __future__ import annotations

from cramph.reported_statechart import ReportedNodeStates
import json
from dataclasses import dataclass, field
from threading import Event
from uuid import UUID, uuid4
from pathlib import Path
from typing_extensions import Any, Iterator

import pytest

from cramph.executor import NoPacing
from semantic_digital_twin.adapters.ros import background_node
from giskardpy.middleware.ros2.action_server import GoalOutcome
from cramph.ros.statechart_presence import StatechartPresence
from giskardpy.middleware.ros2.client_presence import ClientWatchdog
from giskardpy.middleware.ros2.command_publishing import CommandPublisher
from giskardpy.middleware.ros2.control_loop import ControlLoop
from giskardpy.middleware.ros2.exceptions import (
    ClientDisconnectedError,
    ExecutionCanceledException,
    RequiredWorldUpdateNotAppliedError,
    RequiredWorldUpdateNotReceivedError,
    WorldModelModifiedDuringMotionError,
)
from giskardpy.middleware.ros2.feedback_publisher import (
    ActionFeedbackPublisher,
    MotionStatechartPayloadKey,
)
from giskardpy.middleware.ros2.cycle_counter import CycleCounter
from semantic_digital_twin.input_synchronization import (
    InputSynchronizer,
    WorldStateInputs,
)
from giskardpy.middleware.ros2.plot_archive import GoalPlotKind, RunPlotDirectory
from giskardpy.middleware.ros2.motion_goal import DebugOutput, MotionGoal
from giskardpy.middleware.ros2.motion_server import MotionServer
from giskardpy.motion_statechart.debug_expression_publisher import (
    DebugExpressionPublishing,
)
from giskardpy.middleware.ros2.world_updates import OutgoingWorldUpdates
from cramph.exceptions import (
    ParticipantBusyError,
    SelfInStartConditionError,
    StatechartRunCancelledError,
)
from cramph.statechart_run import (
    StatechartRunAcceptance,
    StatechartRunCancellation,
    StatechartRunEnd,
    StatechartRunMailbox,
    StatechartRunOffer,
    StatechartRunRefusal,
    StatechartRunStart,
)
from giskardpy.motion_statechart.graph_node import EndMotion
from cramph.monitors import CountSimulationTimeSeconds
from cramph.statechart import Statechart
from cramph.nodes_for_testing import ConstTrueNode
from giskardpy.qp.qp_controller_config import QPControllerConfig
from cramph.statechart_run import ErrorReport
from krrood.adapters.json_serializer import from_json
from krrood.exceptions import DataclassException
from krrood.utils import get_full_class_name
from krrood_synchronization.exceptions import DivergedFromPublisherError
from krrood_synchronization.messages import MessageOrigin, Sender, StreamPosition
from semantic_digital_twin.callbacks.callback import StateChangeCallback
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_state_trajectory_plotter import (
    WorldStateTrajectoryPlotter,
)
from giskardpy.motion_control import MotionControl, WorldStateTrajectoryRecording
from cramph.context import StatechartContext
from cramph.data_types import Framework
from cramph.executor import ExecutorExtension, StatechartExecutor


from ...cramph_test.dataset.statechart_run_mimics import (
    ChannelOnBus,
    StatechartRunBus,
)
from ...cramph_test.dataset.statechart_stream_mimics import (
    TickedSynchronizerPublishingIntoList,
)
from ...cramph_test.dataset.stepping_clock import SteppingClock
from ...cramph_test.test_ros.test_statechart_presence import (
    announcement_message,
    let_announcements_stop,
)
from ...krrood_synchronization_test.test_topic_synchronizer import unique_topic

# %% mimics of the ros facing collaborators


@dataclass(kw_only=True)
class GoalQueueMimic:
    """
    Stands in for the action server: hands out one goal and records the outcome.
    """

    goal_json: str | None = None
    """
    The goal that is waiting to be accepted, or ``None`` if there is none.
    """

    action_name: str = "mimic"
    """
    Name reported in cancel exceptions.
    """

    goal_id: int = -1
    """
    Number of goals accepted so far.
    """

    cancel_requested: bool = False
    """
    Whether the current goal should be canceled.
    """

    goal_msg: Any | None = field(init=False, default=None)
    """
    Request of the accepted goal.
    """

    result_message: Any | None = field(init=False, default=None)
    """
    Result built for the accepted goal.
    """

    outcome: GoalOutcome | None = field(init=False, default=None)
    """
    Whether the goal was marked as succeeded, aborted or canceled.
    """

    sent_results: list[Any] = field(init=False, default_factory=list)
    """
    Every result that was handed back to a client.
    """

    feedback_messages: list[Any] = field(init=False, default_factory=list)
    """
    Every feedback message that was published.
    """

    rejects_goals: Event = field(init=False, default_factory=Event)
    """
    Set while the server runs a statechart its peers offered.
    """

    def has_goal(self) -> bool:
        return self.goal_json is not None

    def is_running_goal(self) -> bool:
        return self.goal_msg is not None

    def accept_goal(self) -> None:
        self.goal_msg = GoalMessageMimic(goal=self.goal_json)
        self.goal_json = None
        self.goal_id += 1

    def is_cancel_requested(self) -> bool:
        return self.cancel_requested

    def loginfo(self, *, message: str) -> None:
        pass

    def send_feedback(self, *, message: Any) -> None:
        self.feedback_messages.append(message)

    def set_canceled(self) -> None:
        self.outcome = GoalOutcome.CANCELED

    def set_aborted(self) -> None:
        self.outcome = GoalOutcome.ABORTED

    def set_succeeded(self) -> None:
        self.outcome = GoalOutcome.SUCCEEDED

    def send_result(self) -> None:
        self.sent_results.append(self.result_message)
        self.goal_msg = None


@dataclass(kw_only=True)
class GoalMessageMimic:
    """
    Stands in for the goal request of the action.
    """

    goal: str
    """
    The motion statechart as json.
    """


@dataclass(kw_only=True)
class WorldUpdatesMimic:
    """
    Stands in for the incoming world updates, counting how they are drained and
    recording what the server had already done whenever it asked about a position.
    """

    executor: StatechartExecutor | None = None
    """
    The executor whose compiled motion statechart is observed while a goal waits.
    """

    applied_batches: int = 0
    """
    How often everything that was received was applied.
    """

    applied_state_update_batches: int = 0
    """
    How often the state up to the next model change was applied.
    """

    pending_model_change: bool = False
    """
    Whether a model change is waiting to be applied.
    """

    drains_until_caught_up: int | None = None
    """
    How many drains it takes until an awaited position counts as applied, or ``None`` if
    it never does.
    """

    awaited_positions: list[StreamPosition] = field(default_factory=list)
    """
    Every position this mimic was asked about.
    """

    compiled_while_waiting: list[bool] = field(default_factory=list)
    """
    Whether a motion statechart was already compiled, per position asked about.
    """

    divergences: dict[MessageOrigin, DivergedFromPublisherError] = field(
        default_factory=dict
    )
    """
    The first failure to apply an update, per publisher.
    """

    def apply_all(self) -> None:
        self.applied_batches += 1
        self.pending_model_change = False

    def apply_state_updates(self) -> None:
        self.applied_state_update_batches += 1

    def has_applied(self, *, position: StreamPosition) -> bool:
        self.awaited_positions.append(position)
        self.compiled_while_waiting.append(
            self.executor is not None and self.executor.statechart is not None
        )
        if self.drains_until_caught_up is None:
            return False
        return self.applied_batches >= self.drains_until_caught_up

    def divergence_from(
        self, *, publisher: MessageOrigin
    ) -> DivergedFromPublisherError | None:
        """
        :param publisher: Another process.
        :return: The divergence from ``publisher`` a test put into :attr:`divergences`.
        """
        return self.divergences.get(publisher)

    @property
    def has_pending_model_change(self) -> bool:
        return self.pending_model_change


@dataclass(kw_only=True)
class PublicationProgressMimic:
    """
    Stands in for the synchronizer that publishes the changes of the world, reporting
    how far it has published.
    """

    published_sequence_number: int = 0
    """
    Sequence number of the message that was published last.
    """

    origin: MessageOrigin = field(
        default_factory=lambda: MessageOrigin(
            sender=Sender(node_name="mimic", process_id=0)
        )
    )
    """
    The publisher the sequence numbers belong to.
    """

    def publish_one_update(self) -> None:
        """
        Pretend that one more change of the world went out.
        """
        self.published_sequence_number += 1

    @property
    def latest_published_position(self) -> StreamPosition:
        return StreamPosition(
            origin=self.origin, sequence_number=self.published_sequence_number
        )


@dataclass(kw_only=True)
class RecordingInputSynchronizer(InputSynchronizer):
    """
    Records in which order inputs are read relative to the control cycles.
    """

    executor: StatechartExecutor = None
    """
    The executor whose control cycles are recorded on every apply.
    """

    applied_at_control_cycles: list[float] = field(default_factory=list)
    """
    The control cycle count at the time of every apply.
    """

    def apply(self) -> bool:
        self.applied_at_control_cycles.append(self.executor.tick_count)
        return False


@dataclass(kw_only=True)
class WritingInputSynchronizer(InputSynchronizer):
    """
    Reports that it wrote into the world state, standing in for an input that received a
    message.
    """

    def apply(self) -> bool:
        return True


@dataclass(kw_only=True)
class RecordingCommandPublisher(CommandPublisher):
    """
    Records how often commands were published and when the robot was stopped.
    """

    published_velocities: list[float] = field(default_factory=list)
    """
    The commanded velocity of every publish.
    """

    stop_count: int = 0
    """
    How often the robot was told to stop.
    """

    world: World = None
    """
    The world the commanded velocities are read from.
    """

    def publish(self) -> None:
        self.published_velocities.append(float(self.world.state.velocities.sum()))

    def stop(self) -> None:
        self.stop_count += 1


@dataclass(kw_only=True)
class PublishingCommandPublisher(CommandPublisher):
    """
    Advances the publication progress once per control cycle, standing in for a goal
    whose changes to the world are published to the other processes.
    """

    publication_progress: PublicationProgressMimic = None
    """
    The progress that is advanced on every publish.
    """

    def publish(self) -> None:
        self.publication_progress.publish_one_update()

    def stop(self) -> None:
        pass


@dataclass(kw_only=True)
class FailingInputSynchronizer(InputSynchronizer):
    """
    Fails while reading its input, standing in for a broken robot interface.
    """

    def apply(self) -> bool:
        raise BrokenInputError()


class BrokenInputError(Exception):
    """
    Raised by :class:`FailingInputSynchronizer`.
    """


def create_error_holding_a_variable() -> SelfInStartConditionError:
    """
    :return: The error of a node that waits for itself, which holds the observation
        variable of that node and therefore cannot be serialized.
    """
    motion_statechart = Statechart(context=StatechartContext(world=World()))
    motion_statechart.add_node(node=(node := ConstTrueNode(name="waits for itself")))
    with pytest.raises(SelfInStartConditionError) as error:
        node.start_condition = node.observes_true
    return error.value


class UnserializableFailureInputSynchronizer(InputSynchronizer):
    """
    Fails while reading its input with an error that cannot be serialized.
    """

    def apply(self) -> bool:
        raise create_error_holding_a_variable()


@dataclass(kw_only=True)
class InterruptingInputSynchronizer(InputSynchronizer):
    """
    Raises KeyboardInterrupt while reading its input, standing in for a process
    interrupted mid-goal.
    """

    def apply(self) -> bool:
        raise KeyboardInterrupt


@dataclass(kw_only=True)
class CycleWatchingGoalCanceler(InputSynchronizer):
    """
    Watches the completed cycles from inside the control loop and cancels the goal once
    enough of them passed, standing in for a client that cancels a never-ending motion.
    """

    cycle_counter: CycleCounter = None
    """
    The counter that is watched.
    """

    action_server: GoalQueueMimic | None = None
    """
    The action server the cancel request is written to.
    """

    ticks_until_cancel: int = 5
    """
    How many ticks to observe before requesting the cancel.
    """

    observed_ticks: int = 0
    """
    How many ticks were observed while the goal was running.
    """

    def apply(self) -> bool:
        self.observed_ticks = self.cycle_counter.completed_cycles
        if self.observed_ticks >= self.ticks_until_cancel:
            self.action_server.cancel_requested = True
        return False


@dataclass(kw_only=True)
class CycleWatchingClientDisconnector(InputSynchronizer):
    """
    Watches the completed cycles from inside the control loop, lets the client of the
    goal announce the statechart Giskard runs and later disappear, standing in for a
    client that dies in the middle of a never- ending motion.
    """

    cycle_counter: CycleCounter = None
    """
    The counter that is watched.
    """

    client_presence: StatechartPresence | None = None
    """
    The presence of Giskard, which hears the client's announcements.
    """

    client: Sender | None = None
    """
    The client that announces itself and leaves.
    """

    ticks_until_first_announcement: int = 0
    """
    How many ticks to observe before the client announces itself.
    """

    ticks_until_disconnect: int = 5
    """
    How many ticks to observe before the client leaves.
    """

    announced: bool = field(init=False, default=False)
    """
    Whether the client has already announced itself.
    """

    disconnected: bool = field(init=False, default=False)
    """
    Whether the client's announcements have already been let to stop.
    """

    def apply(self) -> bool:
        completed_cycles = self.cycle_counter.completed_cycles
        if (
            not self.announced
            and completed_cycles >= self.ticks_until_first_announcement
        ):
            [statechart_id] = self.client_presence.announced_statechart_ids
            self.client_presence.receive_announcement(
                announcement_message(statechart_id=statechart_id, peer=self.client)
            )
            self.announced = True
        if not self.disconnected and completed_cycles >= self.ticks_until_disconnect:
            let_announcements_stop(self.client_presence)
            self.disconnected = True
        return False


@dataclass(kw_only=True)
class GoalRejectionRecorder(InputSynchronizer):
    """
    Records in every control cycle whether the action server rejects goals.
    """

    action_server: GoalQueueMimic
    """
    The action server whose rejection is recorded.
    """

    rejects_goals_per_cycle: list[bool] = field(default_factory=list)
    """
    Whether goals were rejected, per control cycle.
    """

    def apply(self) -> bool:
        self.rejects_goals_per_cycle.append(self.action_server.rejects_goals.is_set())
        return False


@dataclass(kw_only=True)
class CycleWatchingRunCanceler(InputSynchronizer):
    """
    Cancels a run after a few control cycles, standing in for the initiator of a run
    that failed while the motion was going on.
    """

    initiator: PlanSide
    """
    The side that cancels.
    """

    statechart_id: UUID
    """
    The statechart whose run is canceled.
    """

    cycles_until_cancel: int = 5
    """
    How many control cycles to run before canceling.
    """

    observed_cycles: int = 0
    """
    How many control cycles were observed so far.
    """

    def apply(self) -> bool:
        self.observed_cycles += 1
        if self.observed_cycles == self.cycles_until_cancel:
            self.initiator.channel.send(
                message=StatechartRunCancellation(
                    statechart_id=self.statechart_id, sender=self.initiator.sender
                )
            )
        return False


@dataclass(kw_only=True, eq=False)
class StateChangeRecorder(StateChangeCallback):
    """
    Records every announced state change, standing in for the publishers that observe
    the world through its callbacks.
    """

    announced_changes: int = 0
    """
    How often a state change was announced to the observers of the world.
    """

    def on_state_change(self, **kwargs) -> None:
        self.announced_changes += 1


@dataclass(kw_only=True)
class PendingModelChangeInjector(InputSynchronizer):
    """
    Announces a pending model change after a few control cycles, standing in for another
    process that changes the world model mid-motion.
    """

    world_updates: WorldUpdatesMimic | None = None
    """
    The incoming updates the model change is announced on.
    """

    cycles_until_model_change: int = 5
    """
    How many control cycles to run before the model change is announced.
    """

    observed_cycles: int = 0
    """
    How many control cycles were observed so far.
    """

    def apply(self) -> bool:
        self.observed_cycles += 1
        if self.observed_cycles >= self.cycles_until_model_change:
            self.world_updates.pending_model_change = True
        return False


@dataclass(kw_only=True)
class FailingTrajectoryPlotter(WorldStateTrajectoryPlotter):
    """
    Fails while drawing its plot, standing in for a broken plotting backend.
    """

    def plot_trajectory(self, *, file_name: Path) -> None:
        """
        Fail instead of plotting.
        """
        raise BrokenPlotError()


@dataclass(kw_only=True)
class BrokenPlotError(DataclassException):
    """
    Raised by :class:`FailingTrajectoryPlotter`.
    """

    def error_message(self) -> str:
        return "The plotting backend is broken."

    def suggest_correction(self) -> str:
        return "Repair the plotting backend."


@dataclass(kw_only=True)
class StopObservingTrajectoryPlotter(WorldStateTrajectoryPlotter):
    """
    Notes how often the robot was stopped when it is asked to plot, instead of plotting.
    """

    command_publisher: RecordingCommandPublisher
    """
    The publisher whose stops are counted.
    """

    stop_count_when_plotted: int | None = field(init=False, default=None)
    """
    How often the robot was stopped when the plot was asked for; None until then.
    """

    def plot_trajectory(self, *, file_name: Path) -> None:
        """
        Note how often the robot was stopped instead of plotting.
        """
        self.stop_count_when_plotted = self.command_publisher.stop_count


# %% fixtures


@dataclass(kw_only=True)
class PlanSide:
    """
    The peer that offers statecharts to the motion server, on its own channel to the run
    bus of the server.
    """

    channel: ChannelOnBus
    """
    Carries the offers to the server and its answers back.
    """

    server: Sender
    """
    The peer the motion server is.
    """

    sender: Sender = field(
        default_factory=lambda: Sender(node_name="plan", process_id=1)
    )
    """
    The peer the plan side is.
    """

    def offer(
        self,
        *,
        statechart: Statechart,
        statechart_position: StreamPosition | None = None,
        required_positions: list[StreamPosition] | None = None,
    ) -> StatechartRunMailbox:
        """
        Offer `statechart` to the server, and start its run right away.

        :param statechart_position: How far the plan side's copy published, if it did.
        :return: What the plan side receives about the run.
        """
        if statechart_position is None:
            statechart_position = StreamPosition(
                origin=MessageOrigin(
                    sender=self.sender, model_id=statechart.statechart_id
                )
            )
        mailbox = self.channel.follow_run(
            statechart_id=statechart.statechart_id, receiver=self.sender
        )
        self.channel.send(
            message=StatechartRunOffer(
                statechart_id=statechart.statechart_id,
                sender=self.sender,
                statechart_document=json.dumps(statechart.to_json()),
                required_frameworks=[Framework.GISKARDPY],
                statechart_position=statechart_position,
                required_positions=required_positions or [],
            )
        )
        self.channel.send(
            message=StatechartRunStart(
                statechart_id=statechart.statechart_id,
                sender=self.sender,
                participants=[self.server],
            )
        )
        return mailbox


def create_executor(*additional_extensions: ExecutorExtension) -> StatechartExecutor:
    """
    Build an executor that simulates as fast as possible in an empty world, with
    `additional_extensions` after motion control.
    """
    return StatechartExecutor(
        context=StatechartContext(world=World()),
        pacer=NoPacing(),
        extensions=[
            MotionControl(
                qp_controller_config=QPControllerConfig.create_with_simulation_defaults()
            ),
            *additional_extensions,
        ],
    )


def feedback_data(message: Any) -> dict:
    """
    The payload of a published feedback message.
    """
    return json.loads(message.feedback)


def reported_error(result: dict) -> Exception | None:
    """
    :param result: The payload of the result of a goal that failed.
    :return: The error it reports, rebuilt.
    """
    return from_json(result["error"]).rebuild_error()


def create_motion_statechart(*, seconds: float) -> Statechart:
    """
    :return: A motion statechart that ends after `seconds` of simulated time.
    """
    motion_statechart = Statechart(context=StatechartContext(world=World()))
    motion_statechart.add_node(
        node=(counter := CountSimulationTimeSeconds(seconds=seconds))
    )
    motion_statechart.add_node(node=EndMotion.when_true(node=counter))
    return motion_statechart


def create_goal_json(
    seconds: float = 0.5,
    required_position: StreamPosition | None = None,
    client: Sender | None = None,
    debug_output: DebugOutput = DebugOutput(),
) -> str:
    """
    Build the json of a goal whose motion ends after the given simulated time.

    A goal that names no client comes from one that no check recognizes, which is what
    every test that is not about a client leaving wants.
    """
    motion_statechart = create_motion_statechart(seconds=seconds)
    if client is None:
        client = Sender(node_name="unwatched_client", process_id=0)
    goal = MotionGoal.from_motion_statechart(
        motion_statechart=motion_statechart,
        client=client,
        required_position=required_position,
        debug_output=debug_output,
    )
    return json.dumps(goal.to_json())


@dataclass(kw_only=True)
class MotionServerFixture:
    """
    A motion server wired to mimics, so its lifecycle can be driven from a test.
    """

    executor: StatechartExecutor
    action_server: GoalQueueMimic
    world_updates: WorldUpdatesMimic
    publication_progress: PublicationProgressMimic
    motion_server: MotionServer
    control_loop: ControlLoop
    client: Sender
    """
    The client whose goals the tests send.
    """

    client_presence: StatechartPresence
    command_publisher: RecordingCommandPublisher
    idle_input: RecordingInputSynchronizer
    control_input: RecordingInputSynchronizer
    debug_expression_publishing: DebugExpressionPublishing
    trajectory_recording: WorldStateTrajectoryRecording
    """
    The recording of :attr:`executor`, switched off until a goal asks for its plot.
    """

    cycle_counter: CycleCounter

    statechart_synchronizer: TickedSynchronizerPublishingIntoList
    """
    Publishes the changes of the motion statechart of every goal.
    """

    plan_side: PlanSide
    """
    Offers statecharts to the server.
    """


def giskard_statechart_synchronizer() -> TickedSynchronizerPublishingIntoList:
    """
    :return: A synchronizer of Giskard's motion statecharts that publishes into a list.
    """
    return TickedSynchronizerPublishingIntoList(
        sender=Sender(node_name="giskard", process_id=0)
    )


@pytest.fixture()
def motion_server(
    init_background_node, tmp_path: Path
) -> Iterator[MotionServerFixture]:
    """
    A motion server wired to mimics, whose trajectory plots go to a temporary directory.
    """
    debug_expression_publishing = DebugExpressionPublishing(
        ros_node=background_node.get_node(), publishes_markers=False
    )
    trajectory_recording = WorldStateTrajectoryRecording(appends_every_tick=False)
    statechart_synchronizer = giskard_statechart_synchronizer()
    executor = create_executor(
        trajectory_recording, debug_expression_publishing, statechart_synchronizer
    )
    world = executor.context.world
    action_server = GoalQueueMimic()
    world_updates = WorldUpdatesMimic(executor=executor)
    publication_progress = PublicationProgressMimic()
    outgoing_world_updates = OutgoingWorldUpdates(
        world_synchronizer=publication_progress
    )
    feedback_publisher = ActionFeedbackPublisher(
        executor=executor,
        action_server=action_server,
        outgoing_world_updates=outgoing_world_updates,
        statechart_synchronizer=statechart_synchronizer,
    )
    command_publisher = RecordingCommandPublisher(world=world)
    control_input = RecordingInputSynchronizer(world=world, executor=executor)
    cycle_counter = CycleCounter()
    client = Sender(node_name="watched_client", process_id=1)
    giskard = Sender(node_name="giskard", process_id=0)
    client_presence = StatechartPresence(
        node=background_node.get_node(),
        peer=giskard,
        topic_name=unique_topic(scenario="motion_server_presence"),
        clock=SteppingClock(),
    )
    client_watchdog = ClientWatchdog(presence=client_presence)
    control_loop = ControlLoop(
        executor=executor,
        feedback_publisher=feedback_publisher,
        inputs=WorldStateInputs(world=world, synchronizers=[control_input]),
        cycle_counter=cycle_counter,
        world_updates=world_updates,
        command_publishers=[command_publisher],
    )
    idle_input = RecordingInputSynchronizer(world=world, executor=executor)
    run_bus = StatechartRunBus()
    server = MotionServer(
        sender=giskard,
        framework=Framework.GISKARDPY,
        channel=ChannelOnBus(bus=run_bus),
        presence=client_presence,
        executor=executor,
        action_server=action_server,
        control_loop=control_loop,
        client_watchdog=client_watchdog,
        world_updates=world_updates,
        outgoing_world_updates=outgoing_world_updates,
        feedback_publisher=feedback_publisher,
        inputs=WorldStateInputs(world=world, synchronizers=[idle_input]),
        cycle_counter=cycle_counter,
        debug_expression_publishing=debug_expression_publishing,
        trajectory_recording=trajectory_recording,
        statechart_synchronizer=statechart_synchronizer,
        plot_directory=RunPlotDirectory(path=tmp_path),
    )
    yield MotionServerFixture(
        executor=executor,
        action_server=action_server,
        world_updates=world_updates,
        publication_progress=publication_progress,
        motion_server=server,
        control_loop=control_loop,
        client=client,
        client_presence=client_presence,
        command_publisher=command_publisher,
        idle_input=idle_input,
        control_input=control_input,
        debug_expression_publishing=debug_expression_publishing,
        trajectory_recording=trajectory_recording,
        cycle_counter=cycle_counter,
        statechart_synchronizer=statechart_synchronizer,
        plan_side=PlanSide(channel=ChannelOnBus(bus=run_bus), server=giskard),
    )
    client_presence.stop()


# %% goal lifecycle


class TestGoalResult:
    """
    A goal is always answered, with an outcome that reflects what happened.
    """

    def test_finished_motion_succeeds(self, *, motion_server: MotionServerFixture):
        motion_server.action_server.goal_json = create_goal_json()

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.action_server.outcome == GoalOutcome.SUCCEEDED
        assert len(motion_server.action_server.sent_results) == 1

    def test_a_goal_that_changed_the_world_reports_how_far_it_published(
        self, *, motion_server: MotionServerFixture
    ):
        """
        The client reads the world once the goal is answered, so it has to be told what
        to catch up with first.
        """
        motion_server.action_server.goal_json = create_goal_json()
        motion_server.publication_progress.publish_one_update()
        published_before_goal = (
            motion_server.publication_progress.published_sequence_number
        )
        motion_server.control_loop.command_publishers.append(
            PublishingCommandPublisher(
                publication_progress=motion_server.publication_progress
            )
        )

        motion_server.motion_server.run_idle_cycle()

        result = json.loads(motion_server.action_server.sent_results[0].result)
        position = from_json(result["published_position"])
        assert position.sequence_number > published_before_goal
        assert (
            position.sequence_number
            == motion_server.publication_progress.published_sequence_number
        )

    def test_a_goal_that_changed_nothing_reports_no_position(
        self, *, motion_server: MotionServerFixture
    ):
        """
        There is nothing to catch up with when the world published nothing, and waiting
        for a position that was already passed before the goal would never return.
        """
        motion_server.action_server.goal_json = create_goal_json()

        motion_server.motion_server.run_idle_cycle()

        result = json.loads(motion_server.action_server.sent_results[0].result)
        assert "published_position" not in result

    def test_canceled_goal_is_reported_as_canceled(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.action_server.goal_json = create_goal_json(seconds=100.0)
        motion_server.action_server.cancel_requested = True

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.action_server.outcome == GoalOutcome.CANCELED

    def test_broken_input_aborts_the_goal(self, *, motion_server: MotionServerFixture):
        motion_server.control_loop.inputs.synchronizers = [
            FailingInputSynchronizer(world=motion_server.executor.context.world)
        ]
        motion_server.action_server.goal_json = create_goal_json()

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.action_server.outcome == GoalOutcome.ABORTED
        assert len(motion_server.action_server.sent_results) == 1

    def test_the_reason_of_a_failure_is_reported(
        self, *, motion_server: MotionServerFixture
    ):
        """
        A motion terminated by a world model modification can be sent again, so the
        client has to be able to tell it apart from a real failure.
        """
        inject_modification = PendingModelChangeInjector(
            world=motion_server.executor.context.world,
            world_updates=motion_server.world_updates,
            cycles_until_model_change=5,
        )
        motion_server.control_loop.inputs.synchronizers.append(inject_modification)
        motion_server.action_server.goal_json = create_goal_json(seconds=1000.0)

        motion_server.motion_server.run_idle_cycle()

        result = json.loads(motion_server.action_server.sent_results[0].result)
        assert isinstance(reported_error(result), WorldModelModifiedDuringMotionError)

    def test_the_fields_of_a_failure_survive_the_round_trip(
        self, *, motion_server: MotionServerFixture
    ):
        """
        An error only helps a client if it arrives with the details it was raised with.
        """
        result = motion_server.motion_server.create_result(
            error=ExecutionCanceledException(action_server_name="mimic", goal_id=7)
        )

        error = reported_error(json.loads(result.result))

        assert error.action_server_name == "mimic"
        assert error.goal_id == 7

    def test_a_failure_that_cannot_be_serialized_is_reported_by_its_message(
        self, *, motion_server: MotionServerFixture
    ):
        """
        An error holding objects of the running motion cannot travel to the client,
        which still has to learn what went wrong.
        """
        failure = create_error_holding_a_variable()

        result = motion_server.motion_server.create_result(error=failure)

        report = from_json(json.loads(result.result)["error"])
        assert report == ErrorReport(
            error_class_name=get_full_class_name(SelfInStartConditionError),
            message=str(failure),
        )

    def test_a_failure_that_cannot_be_serialized_still_answers_the_client(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.control_loop.inputs.synchronizers = [
            UnserializableFailureInputSynchronizer(
                world=motion_server.executor.context.world
            )
        ]
        motion_server.action_server.goal_json = create_goal_json()

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.action_server.outcome == GoalOutcome.ABORTED
        assert len(motion_server.action_server.sent_results) == 1

    def test_a_successful_goal_reports_no_failure(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.action_server.goal_json = create_goal_json()

        motion_server.motion_server.run_idle_cycle()

        result = json.loads(motion_server.action_server.sent_results[0].result)
        assert "error" not in result


class TestStatesOfAFailedGoal:
    """
    A goal reports only the states of its own statechart.
    """

    def test_a_goal_failing_before_it_compiled_reports_no_states(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        """
        A goal that never compiled has no states of its own, so it reports none.
        """
        motion_server.action_server.goal_json = create_goal_json()
        motion_server.motion_server.run_idle_cycle()
        motion_server.action_server.goal_json = "not a goal"

        motion_server.motion_server.run_idle_cycle()

        result = json.loads(motion_server.action_server.sent_results[-1].result)
        assert MotionStatechartPayloadKey.STATECHART_POSITION not in result


class TestCleanupAfterGoal:
    """
    Whatever happens to a goal, the robot is stopped and the client is answered.
    """

    def test_robot_is_stopped_after_a_successful_goal(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.action_server.goal_json = create_goal_json()

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.command_publisher.stop_count == 1

    def test_robot_is_stopped_after_a_failed_goal(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.control_loop.inputs.synchronizers = [
            FailingInputSynchronizer(world=motion_server.executor.context.world)
        ]
        motion_server.action_server.goal_json = create_goal_json()

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.command_publisher.stop_count == 1

    def test_feedback_is_published_at_the_end_of_the_goal(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.action_server.goal_json = create_goal_json()

        motion_server.motion_server.run_idle_cycle()

        assert len(motion_server.action_server.feedback_messages) > 0


class TestDebugExpressions:
    """
    Each goal decides whether the debug expressions of its running nodes are published.
    """

    @pytest.mark.parametrize("publishes_expression_markers", [True, False])
    def test_the_goal_switches_publishing_its_debug_expressions(
        self, *, motion_server: MotionServerFixture, publishes_expression_markers
    ):
        """
        The goal's flag overrides whatever the previous goal left the marker publishing
        switched to.
        """
        publishing = motion_server.debug_expression_publishing
        publishing.publishes_markers = not publishes_expression_markers
        motion_server.action_server.goal_json = create_goal_json(
            debug_output=DebugOutput(
                publishes_expression_markers=publishes_expression_markers
            )
        )

        motion_server.motion_server.run_idle_cycle()

        assert publishing.publishes_markers is publishes_expression_markers


class TestTrajectoryPlot:
    """
    Each goal decides whether its trajectory is recorded and plotted.
    """

    def trajectory_plot_file(self, *, motion_server: MotionServerFixture) -> Path:
        """
        :return: Where the plot of the goal that ran last is expected.
        """
        return motion_server.motion_server.plot_directory.goal_plot_path(
            plot_kind=GoalPlotKind.TRAJECTORY,
            goal_id=motion_server.action_server.goal_id,
        )

    @pytest.mark.parametrize("plots_trajectory", [True, False])
    def test_the_goal_switches_recording_its_trajectory(
        self, *, motion_server: MotionServerFixture, plots_trajectory: bool
    ):
        """
        The goal's flag overrides whatever the previous goal left the recording switched
        to.
        """
        recording = motion_server.trajectory_recording
        recording.appends_every_tick = not plots_trajectory
        motion_server.action_server.goal_json = create_goal_json(
            debug_output=DebugOutput(plots_trajectory=plots_trajectory)
        )

        motion_server.motion_server.run_idle_cycle()

        assert recording.appends_every_tick is plots_trajectory

    def test_a_goal_that_asks_for_its_trajectory_plot_gets_it(
        self, *, motion_server: MotionServerFixture
    ):
        """
        The plot of a goal that asks for it is written once the goal succeeded.
        """
        motion_server.action_server.goal_json = create_goal_json(
            debug_output=DebugOutput(plots_trajectory=True)
        )

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.action_server.outcome == GoalOutcome.SUCCEEDED
        assert self.trajectory_plot_file(motion_server=motion_server).is_file()

    def test_a_goal_that_does_not_ask_gets_no_trajectory_plot(
        self, *, motion_server: MotionServerFixture
    ):
        """
        A goal that does not ask for its plot leaves no file behind.
        """
        motion_server.action_server.goal_json = create_goal_json()

        motion_server.motion_server.run_idle_cycle()

        assert not self.trajectory_plot_file(motion_server=motion_server).exists()

    def test_the_robot_is_stopped_before_the_trajectory_is_plotted(
        self, *, motion_server: MotionServerFixture
    ):
        """
        Drawing takes long, and a robot must not keep its last command meanwhile.
        """
        plotter = StopObservingTrajectoryPlotter(
            command_publisher=motion_server.command_publisher
        )
        motion_server.trajectory_recording.plotter = plotter
        motion_server.action_server.goal_json = create_goal_json(
            debug_output=DebugOutput(plots_trajectory=True)
        )

        motion_server.motion_server.run_idle_cycle()

        assert plotter.stop_count_when_plotted == 1

    def test_a_canceled_goal_gets_its_trajectory_plot(
        self, *, motion_server: MotionServerFixture
    ):
        """
        The plot is written whatever the outcome, so a canceled motion can be debugged.
        """
        motion_server.control_loop.inputs.synchronizers.append(
            CycleWatchingGoalCanceler(
                world=motion_server.executor.context.world,
                cycle_counter=motion_server.cycle_counter,
                action_server=motion_server.action_server,
            )
        )
        motion_server.action_server.goal_json = create_goal_json(
            seconds=1000.0, debug_output=DebugOutput(plots_trajectory=True)
        )

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.action_server.outcome == GoalOutcome.CANCELED
        assert self.trajectory_plot_file(motion_server=motion_server).is_file()

    def test_an_aborted_goal_gets_its_trajectory_plot(
        self, *, motion_server: MotionServerFixture
    ):
        """
        The plot is written whatever the outcome, so a failed motion can be debugged.
        """
        motion_server.control_loop.inputs.synchronizers = [
            CycleWatchingClientDisconnector(
                world=motion_server.executor.context.world,
                cycle_counter=motion_server.cycle_counter,
                client_presence=motion_server.client_presence,
                client=motion_server.client,
            )
        ]
        motion_server.action_server.goal_json = create_goal_json(
            seconds=1000.0,
            client=motion_server.client,
            debug_output=DebugOutput(plots_trajectory=True),
        )

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.action_server.outcome == GoalOutcome.ABORTED
        assert self.trajectory_plot_file(motion_server=motion_server).is_file()

    def test_a_goal_failing_before_it_compiled_gets_no_trajectory_plot(
        self, *, motion_server: MotionServerFixture
    ):
        """
        A goal that never moved has no trajectory, and must not be given the plot of the
        goal before it.
        """
        motion_server.action_server.goal_json = create_goal_json(
            debug_output=DebugOutput(plots_trajectory=True)
        )
        motion_server.motion_server.run_idle_cycle()
        motion_server.motion_server.world_update_timeout = 0.2
        motion_server.action_server.goal_json = create_goal_json(
            required_position=StreamPosition(
                origin=MessageOrigin(sender=Sender(node_name="client", process_id=1)),
                sequence_number=4,
            ),
            debug_output=DebugOutput(plots_trajectory=True),
        )

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.action_server.outcome == GoalOutcome.ABORTED
        assert not self.trajectory_plot_file(motion_server=motion_server).exists()

    def test_a_failing_trajectory_plot_keeps_the_goal_succeeded(
        self, *, motion_server: MotionServerFixture
    ):
        """
        The plot is debug output, so its failure does not change what the motion did.
        """
        motion_server.trajectory_recording.plotter = FailingTrajectoryPlotter()
        motion_server.action_server.goal_json = create_goal_json(
            debug_output=DebugOutput(plots_trajectory=True)
        )

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.action_server.outcome == GoalOutcome.SUCCEEDED

    def test_a_failing_trajectory_plot_keeps_the_server_taking_goals(
        self, *, motion_server: MotionServerFixture
    ):
        """
        A failing plot never escapes the idle cycle, so the next goal is still answered.
        """
        motion_server.trajectory_recording.plotter = FailingTrajectoryPlotter()
        motion_server.action_server.goal_json = create_goal_json(
            debug_output=DebugOutput(plots_trajectory=True)
        )
        motion_server.motion_server.run_idle_cycle()

        motion_server.action_server.goal_json = create_goal_json()
        motion_server.motion_server.run_idle_cycle()

        assert len(motion_server.action_server.sent_results) == 2


class TestStatechartStream:
    """
    The client follows the motion statechart on the statechart topic, so it is told how
    far the stream reached when it reads the states or the result.
    """

    def test_the_result_names_the_update_with_the_final_states(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.action_server.goal_json = create_goal_json()

        motion_server.motion_server.run_idle_cycle()

        result = json.loads(motion_server.action_server.sent_results[0].result)
        last_update = from_json(
            motion_server.statechart_synchronizer.take_published()[-1]
        )
        assert (
            from_json(result[MotionStatechartPayloadKey.STATECHART_POSITION])
            == last_update.position
        )
        assert last_update.node_states.reports_same_states_as(
            other=ReportedNodeStates.from_statechart(
                statechart=motion_server.executor.statechart,
                tick_count=motion_server.executor.tick_count,
                position=last_update.position,
                ticking_framework=motion_server.statechart_synchronizer.ticking_framework,
            )
        )

    def test_a_goal_failing_before_it_compiled_names_no_position(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.action_server.goal_json = "not a goal"

        motion_server.motion_server.run_idle_cycle()

        result = json.loads(motion_server.action_server.sent_results[-1].result)
        assert MotionStatechartPayloadKey.STATECHART_POSITION not in result


# %% input synchronization


class TestStateChangeAnnouncement:
    """
    Announcing a state change recomputes the forward kinematics and reaches every
    observer of the world, so it is only worth doing when an input wrote something.
    """

    def test_nothing_is_announced_when_no_input_wrote(self, *, init_background_node):
        world = World()
        inputs = WorldStateInputs(world=world, synchronizers=[])
        recorder = StateChangeRecorder(_world=world)

        inputs.synchronize()

        assert recorder.announced_changes == 0

    def test_the_change_is_announced_when_an_input_wrote(self, *, init_background_node):
        world = World()
        inputs = WorldStateInputs(
            world=world, synchronizers=[WritingInputSynchronizer(world=world)]
        )
        recorder = StateChangeRecorder(_world=world)

        inputs.synchronize()

        assert recorder.announced_changes == 1

    def test_the_state_is_announced_on_request_even_when_no_input_wrote(
        self, *, init_background_node
    ):
        """
        The idle loop needs this: nothing else announces while no goal is running, so
        the observers of the world would go stale.
        """
        world = World()
        inputs = WorldStateInputs(world=world, synchronizers=[])
        recorder = StateChangeRecorder(_world=world)

        inputs.synchronize_and_announce()

        assert recorder.announced_changes == 1


# %% control loop


class TestControlCycleOrder:
    """
    Every control cycle reads the robot before it computes the next command.
    """

    def test_inputs_are_read_before_the_controller_ticks(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.action_server.goal_json = create_goal_json()

        motion_server.motion_server.run_idle_cycle()

        applied = motion_server.control_input.applied_at_control_cycles
        assert applied == sorted(applied)
        assert applied[0] == 0
        assert applied[-1] == motion_server.executor.tick_count - 1

    def test_commands_are_published_once_per_cycle(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.action_server.goal_json = create_goal_json()

        motion_server.motion_server.run_idle_cycle()

        assert len(motion_server.command_publisher.published_velocities) == len(
            motion_server.control_input.applied_at_control_cycles
        )


class TestStopClearsCommands:
    """
    Stopping the control loop leaves no commanded motion behind.
    """

    def test_derivatives_are_zeroed(self, *, motion_server: MotionServerFixture):
        world = motion_server.executor.context.world
        world.state.velocities[:] = 1
        world.state.accelerations[:] = 1
        world.state.jerks[:] = 1

        motion_server.control_loop.stop()

        assert not world.state.velocities.any()
        assert not world.state.accelerations.any()
        assert not world.state.jerks.any()

    def test_publishers_are_stopped(self, *, motion_server: MotionServerFixture):
        motion_server.control_loop.stop()

        assert motion_server.command_publisher.stop_count == 1


class TestRobotIsStoppedOnInterrupt:
    """
    A KeyboardInterrupt (raised when the process is asked to shut down) always stops the
    robot before it is allowed to propagate, whether it arrives while idle or mid-goal.
    """

    def test_the_robot_is_stopped_when_interrupted_while_idle(
        self, *, motion_server: MotionServerFixture, monkeypatch: pytest.MonkeyPatch
    ):
        def raise_keyboard_interrupt() -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr(
            motion_server.motion_server, "run_idle_cycle", raise_keyboard_interrupt
        )

        with pytest.raises(KeyboardInterrupt):
            motion_server.motion_server.live()

        assert motion_server.command_publisher.stop_count == 1

    def test_the_robot_is_stopped_when_interrupted_during_a_goal(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.control_loop.inputs.synchronizers = [
            InterruptingInputSynchronizer(world=motion_server.executor.context.world)
        ]
        motion_server.action_server.goal_json = create_goal_json()

        with pytest.raises(KeyboardInterrupt):
            motion_server.motion_server.run_idle_cycle()

        assert motion_server.command_publisher.stop_count == 1


# %% idle loop


class TestIdleLoop:
    """
    While waiting for a goal, Giskard keeps its world in sync with the outside.
    """

    def test_world_updates_of_other_processes_are_applied(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.motion_server.run_idle_cycle()

        assert motion_server.world_updates.applied_batches == 1

    def test_the_state_change_is_announced_to_the_observers_of_the_world(
        self, *, motion_server: MotionServerFixture
    ):
        """
        The idle loop hands the published state to the world callbacks instead of
        calling a publisher itself, so every observer of the world sees it.
        """
        recorder = StateChangeRecorder(_world=motion_server.executor.context.world)

        motion_server.motion_server.run_idle_cycle()

        assert recorder.announced_changes == 1

    def test_inputs_are_read(self, *, motion_server: MotionServerFixture):
        motion_server.motion_server.run_idle_cycle()

        assert len(motion_server.idle_input.applied_at_control_cycles) == 1

    def test_one_cycle_is_counted_per_idle_cycle(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.motion_server.run_idle_cycle()
        motion_server.motion_server.run_idle_cycle()

        assert motion_server.cycle_counter.completed_cycles == 2

    def test_nothing_happens_while_the_world_is_being_modified(
        self, *, motion_server: MotionServerFixture
    ):
        with motion_server.executor.context.world.modify_world():
            motion_server.motion_server.run_idle_cycle()

        assert motion_server.cycle_counter.completed_cycles == 0
        assert motion_server.world_updates.applied_batches == 0


class TestCycleCountingDuringGoals:
    """
    The cycle counter keeps counting while a goal is running, so an observer waiting for
    the server to make progress is never blocked by a motion that only ends on cancel.
    """

    def test_cycles_are_counted_during_a_goal(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.action_server.goal_json = create_goal_json()
        cycles_before_goal = motion_server.cycle_counter.completed_cycles

        motion_server.motion_server.run_idle_cycle()

        control_cycles = len(motion_server.control_input.applied_at_control_cycles)
        assert control_cycles > 1
        assert (
            motion_server.cycle_counter.completed_cycles
            == cycles_before_goal + 1 + control_cycles
        )

    def test_cycles_are_counted_while_a_goal_never_ends_on_its_own(
        self, *, motion_server: MotionServerFixture
    ):
        """
        A goal without an end motion only stops on cancel; an observer must still see
        progress while it runs.
        """
        cancel_after = CycleWatchingGoalCanceler(
            world=motion_server.executor.context.world,
            cycle_counter=motion_server.cycle_counter,
            action_server=motion_server.action_server,
            ticks_until_cancel=5,
        )
        motion_server.control_loop.inputs.synchronizers.append(cancel_after)
        motion_server.action_server.goal_json = create_goal_json(seconds=1000.0)

        motion_server.motion_server.run_idle_cycle()

        assert cancel_after.observed_ticks >= 5
        assert motion_server.action_server.outcome == GoalOutcome.CANCELED


class TestWorldUpdatesDuringGoals:
    """
    State updates of other processes are applied while a goal runs, but a model
    modification invalidates the compiled motion statechart, so it terminates the motion
    instead of being applied under it.
    """

    def test_state_updates_are_applied_once_per_control_cycle(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.action_server.goal_json = create_goal_json()

        motion_server.motion_server.run_idle_cycle()

        control_cycles = len(motion_server.control_input.applied_at_control_cycles)
        assert control_cycles > 1
        assert (
            motion_server.world_updates.applied_state_update_batches == control_cycles
        )

    def test_the_whole_buffer_is_not_applied_while_a_goal_runs(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.action_server.goal_json = create_goal_json()

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.world_updates.applied_batches == 1

    def test_a_pending_model_change_terminates_the_goal(
        self, *, motion_server: MotionServerFixture
    ):
        inject_modification = PendingModelChangeInjector(
            world=motion_server.executor.context.world,
            world_updates=motion_server.world_updates,
            cycles_until_model_change=5,
        )
        motion_server.control_loop.inputs.synchronizers.append(inject_modification)
        motion_server.action_server.goal_json = create_goal_json(seconds=1000.0)

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.action_server.outcome == GoalOutcome.ABORTED
        control_cycles = len(motion_server.control_input.applied_at_control_cycles)
        assert control_cycles < 10, "the goal ran on instead of terminating promptly"

    def test_the_buffered_modification_is_applied_by_the_next_idle_cycle(
        self, *, motion_server: MotionServerFixture
    ):
        inject_modification = PendingModelChangeInjector(
            world=motion_server.executor.context.world,
            world_updates=motion_server.world_updates,
            cycles_until_model_change=5,
        )
        motion_server.control_loop.inputs.synchronizers.append(inject_modification)
        motion_server.action_server.goal_json = create_goal_json(seconds=1000.0)
        motion_server.motion_server.run_idle_cycle()
        assert motion_server.world_updates.has_pending_model_change

        motion_server.motion_server.run_idle_cycle()

        assert not motion_server.world_updates.has_pending_model_change


# %% waiting for the world the goal was built on


class TestWaitingForTheWorldOfTheClient:
    """
    A goal refers to a world its client already changed, so Giskard executes it only
    once that change reached the world it controls.
    """

    def test_a_goal_that_requires_nothing_is_not_delayed(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.action_server.goal_json = create_goal_json()

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.action_server.outcome == GoalOutcome.SUCCEEDED
        assert motion_server.world_updates.awaited_positions == []

    def test_a_goal_waits_until_the_change_it_requires_arrived(
        self, *, motion_server: MotionServerFixture
    ):
        """
        A goal that requires a change of its client's world runs once that change was
        applied.
        """
        position = StreamPosition(
            origin=MessageOrigin(sender=Sender(node_name="client", process_id=1)),
            sequence_number=4,
        )
        motion_server.world_updates.drains_until_caught_up = 3
        motion_server.action_server.goal_json = create_goal_json(
            required_position=position
        )

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.action_server.outcome == GoalOutcome.SUCCEEDED
        assert motion_server.world_updates.awaited_positions[0] == position
        assert motion_server.world_updates.applied_batches == 3

    def test_the_goal_is_not_compiled_before_the_change_arrived(
        self, *, motion_server: MotionServerFixture
    ):
        """
        Compiling resolves the entities the goal refers to against the world, so a goal
        compiled too early would refer to entities the change was supposed to bring.
        """
        motion_server.world_updates.drains_until_caught_up = 3
        motion_server.action_server.goal_json = create_goal_json(
            required_position=StreamPosition(
                origin=MessageOrigin(sender=Sender(node_name="client", process_id=1)),
                sequence_number=4,
            )
        )

        motion_server.motion_server.run_idle_cycle()

        waiting_rounds = len(motion_server.world_updates.awaited_positions)
        assert waiting_rounds > 0, "the goal did not wait at all"
        assert (
            motion_server.world_updates.compiled_while_waiting
            == [False] * waiting_rounds
        )

    def test_a_change_that_never_arrives_aborts_the_goal(
        self, *, motion_server: MotionServerFixture
    ):
        """
        A goal whose required change does not arrive in time is aborted with an error
        that names the change.
        """
        motion_server.motion_server.world_update_timeout = 0.2
        motion_server.action_server.goal_json = create_goal_json(
            required_position=StreamPosition(
                origin=MessageOrigin(sender=Sender(node_name="client", process_id=1)),
                sequence_number=4,
            )
        )

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.action_server.outcome == GoalOutcome.ABORTED
        result = json.loads(motion_server.action_server.sent_results[0].result)
        error = reported_error(result)
        assert isinstance(error, RequiredWorldUpdateNotReceivedError)
        assert error.publisher_name == "client"
        assert error.awaited_sequence_number == 4

    def test_a_change_that_cannot_be_applied_aborts_the_goal_at_once(
        self, *, motion_server: MotionServerFixture
    ):
        """
        A goal whose required change cannot be applied is aborted without waiting for
        the timeout.
        """
        publisher = MessageOrigin(sender=Sender(node_name="client", process_id=1))
        motion_server.world_updates.divergences[publisher] = DivergedFromPublisherError(
            position=StreamPosition(origin=publisher, sequence_number=2)
        )
        motion_server.motion_server.world_update_timeout = 5.0
        motion_server.action_server.goal_json = create_goal_json(
            required_position=StreamPosition(origin=publisher, sequence_number=4)
        )

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.action_server.outcome == GoalOutcome.ABORTED
        result = json.loads(motion_server.action_server.sent_results[0].result)
        assert isinstance(reported_error(result), RequiredWorldUpdateNotAppliedError)


# %% the client of the goal leaving


class TestClientDisconnect:
    """
    A goal outlives its client for as long as nobody notices, which leaves the robot
    executing a plan nobody waits for, so a goal whose client left is stopped.
    """

    def test_a_goal_whose_client_leaves_mid_motion_is_aborted(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.action_server.goal_json = create_goal_json(
            seconds=1000.0, client=motion_server.client
        )
        motion_server.control_loop.inputs.synchronizers = [
            CycleWatchingClientDisconnector(
                world=motion_server.executor.context.world,
                cycle_counter=motion_server.cycle_counter,
                client_presence=motion_server.client_presence,
                client=motion_server.client,
            )
        ]

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.action_server.outcome == GoalOutcome.ABORTED
        result = json.loads(motion_server.action_server.sent_results[0].result)
        error = reported_error(result)
        assert isinstance(error, ClientDisconnectedError)
        assert error.client == motion_server.client

    def test_a_goal_whose_client_announces_itself_mid_motion_is_aborted_when_it_leaves(
        self, *, motion_server: MotionServerFixture
    ):
        """
        A client's first announcement can arrive after its goal was accepted, and that
        goal still has to be stopped once the client is gone.
        """
        late_client = Sender(node_name="late_client", process_id=2)
        motion_server.action_server.goal_json = create_goal_json(
            seconds=100.0, client=late_client
        )
        motion_server.control_loop.inputs.synchronizers = [
            CycleWatchingClientDisconnector(
                world=motion_server.executor.context.world,
                cycle_counter=motion_server.cycle_counter,
                client_presence=motion_server.client_presence,
                client=late_client,
                ticks_until_first_announcement=2,
            )
        ]

        motion_server.motion_server.run_idle_cycle()

        result = json.loads(motion_server.action_server.sent_results[0].result)
        error = reported_error(result)
        assert isinstance(error, ClientDisconnectedError)
        assert error.client == late_client

    def test_the_robot_is_stopped_when_its_client_leaves(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.action_server.goal_json = create_goal_json(
            seconds=1000.0, client=motion_server.client
        )
        motion_server.control_loop.inputs.synchronizers = [
            CycleWatchingClientDisconnector(
                world=motion_server.executor.context.world,
                cycle_counter=motion_server.cycle_counter,
                client_presence=motion_server.client_presence,
                client=motion_server.client,
            )
        ]

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.command_publisher.stop_count == 1

    def test_a_goal_whose_client_stays_runs_to_its_end(
        self, *, motion_server: MotionServerFixture
    ):
        motion_server.action_server.goal_json = create_goal_json(
            client=motion_server.client
        )

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.action_server.outcome == GoalOutcome.SUCCEEDED

    def test_a_goal_from_a_client_nothing_recognizes_runs_to_its_end(
        self, *, motion_server: MotionServerFixture
    ):
        """
        A client Giskard cannot see is not a client that left.
        """
        motion_server.action_server.goal_json = create_goal_json()

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.action_server.outcome == GoalOutcome.SUCCEEDED

    def test_a_finished_goal_stops_being_watched(
        self, *, motion_server: MotionServerFixture
    ):
        """
        The client of a finished goal may leave whenever it wants, and the next goal
        picks its own client.
        """
        motion_server.action_server.goal_json = create_goal_json(
            client=motion_server.client
        )

        motion_server.motion_server.run_idle_cycle()

        assert motion_server.motion_server.client_watchdog.watched_goal is None


# %% statecharts offered by peers


def answer_of(
    *,
    mailbox: StatechartRunMailbox,
    message_type: type[StatechartRunRefusal] | type[StatechartRunEnd],
    motion_server: MotionServerFixture,
) -> Exception | None:
    """
    :return: The error the one answer of `message_type` the server sent reports,
        rebuilt; ``None`` for an end without error.
    """
    [answer] = mailbox.received(message_type=message_type)
    report = answer.reason if isinstance(answer, StatechartRunRefusal) else answer.error
    if report is None:
        return None
    return report.to_exception(
        statechart_id=mailbox.statechart_id,
        peer=answer.sender,
        world=motion_server.executor.context.world,
    )


class TestOfferedStatecharts:
    """
    The motion server runs a statechart its peers offer together with them, beside the
    goals of its action.
    """

    def test_an_offered_statechart_runs_to_its_end(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        mailbox = motion_server.plan_side.offer(
            statechart=create_motion_statechart(seconds=0.5)
        )

        motion_server.motion_server.run_idle_cycle()

        assert len(mailbox.received(message_type=StatechartRunAcceptance)) == 1
        assert (
            answer_of(
                mailbox=mailbox,
                message_type=StatechartRunEnd,
                motion_server=motion_server,
            )
            is None
        )
        assert motion_server.executor.statechart.is_ended()

    def test_the_end_of_a_run_names_how_far_the_server_published(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        mailbox = motion_server.plan_side.offer(
            statechart=create_motion_statechart(seconds=0.5)
        )

        motion_server.motion_server.run_idle_cycle()

        [end] = mailbox.received(message_type=StatechartRunEnd)
        assert end.published_positions == [
            motion_server.statechart_synchronizer.latest_published_position
        ]

    def test_an_offer_whose_world_never_arrives_is_refused(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.motion_server.world_update_timeout = 0.1
        mailbox = motion_server.plan_side.offer(
            statechart=create_motion_statechart(seconds=0.5),
            required_positions=[
                StreamPosition(
                    origin=MessageOrigin(sender=motion_server.plan_side.sender),
                    sequence_number=3,
                )
            ],
        )

        motion_server.motion_server.run_idle_cycle()

        assert isinstance(
            answer_of(
                mailbox=mailbox,
                message_type=StatechartRunRefusal,
                motion_server=motion_server,
            ),
            RequiredWorldUpdateNotReceivedError,
        )

    def test_an_offer_while_a_goal_waits_is_refused(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.action_server.goal_json = create_goal_json()

        mailbox = motion_server.plan_side.offer(
            statechart=create_motion_statechart(seconds=0.5)
        )

        assert isinstance(
            answer_of(
                mailbox=mailbox,
                message_type=StatechartRunRefusal,
                motion_server=motion_server,
            ),
            ParticipantBusyError,
        )

    def test_goals_are_rejected_only_while_an_offered_statechart_runs(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        recorder = GoalRejectionRecorder(
            world=motion_server.executor.context.world,
            action_server=motion_server.action_server,
        )
        motion_server.control_loop.inputs.synchronizers.append(recorder)
        motion_server.plan_side.offer(statechart=create_motion_statechart(seconds=0.5))

        motion_server.motion_server.run_idle_cycle()

        assert recorder.rejects_goals_per_cycle
        assert all(recorder.rejects_goals_per_cycle)
        assert not motion_server.action_server.rejects_goals.is_set()

    def test_a_canceled_run_stops_the_motion(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        canceler = CycleWatchingRunCanceler(
            world=motion_server.executor.context.world,
            initiator=motion_server.plan_side,
            statechart_id=uuid4(),
        )
        motion_server.control_loop.inputs.synchronizers.append(canceler)
        mailbox = motion_server.plan_side.offer(
            statechart=create_motion_statechart(seconds=1000.0)
        )
        canceler.statechart_id = mailbox.statechart_id

        motion_server.motion_server.run_idle_cycle()

        assert isinstance(
            answer_of(
                mailbox=mailbox,
                message_type=StatechartRunEnd,
                motion_server=motion_server,
            ),
            StatechartRunCancelledError,
        )
        assert motion_server.command_publisher.stop_count >= 1
