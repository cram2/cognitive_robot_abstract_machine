"""
Tests of the motion life cycle of :class:`MotionServer`: the statecharts its peers offer
to run together.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

import json
import pytest
from typing_extensions import Iterator

from cramph.context import StatechartContext
from cramph.data_types import Framework
from cramph.exceptions import (
    PeerLeftStatechartError,
    SelfInStartConditionError,
    StatechartRunCancelledError,
)
from cramph.executor import ExecutorExtension, NoPacing, StatechartExecutor
from cramph.monitors import CountSimulationTimeSeconds
from cramph.nodes_for_testing import ConstTrueNode
from cramph.reported_statechart import ReportedNodeStates
from cramph.ros.statechart_presence import StatechartPresence
from cramph.statechart import Statechart
from cramph.statechart_run import (
    ErrorReport,
    StatechartRunAcceptance,
    StatechartRunCancellation,
    StatechartRunEnd,
    StatechartRunMailbox,
    StatechartRunOffer,
    StatechartRunRefusal,
    StatechartRunStart,
)
from giskardpy.middleware.ros2.command_publishing import CommandPublisher
from giskardpy.middleware.ros2.control_loop import ControlLoop
from giskardpy.middleware.ros2.cycle_counter import CycleCounter
from giskardpy.middleware.ros2.debug_output import DebugOutput
from giskardpy.middleware.ros2.exceptions import (
    RequiredWorldUpdateNotAppliedError,
    RequiredWorldUpdateNotReceivedError,
    WorldModelModifiedDuringMotionError,
)
from giskardpy.middleware.ros2.motion_server import MotionServer
from giskardpy.middleware.ros2.plot_archive import GoalPlotKind, RunPlotDirectory
from giskardpy.middleware.ros2.world_updates import OutgoingWorldUpdates
from giskardpy.motion_control import MotionControl, WorldStateTrajectoryRecording
from giskardpy.motion_statechart.debug_expression_publisher import (
    DebugExpressionPublishing,
)
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.qp.qp_controller_config import QPControllerConfig
from krrood.adapters.json_serializer import from_json
from krrood.exceptions import DataclassException
from krrood.utils import get_full_class_name
from krrood_synchronization.exceptions import DivergedFromPublisherError
from krrood_synchronization.messages import MessageOrigin, Sender, StreamPosition
from semantic_digital_twin.adapters.ros import background_node
from semantic_digital_twin.callbacks.callback import StateChangeCallback
from semantic_digital_twin.input_synchronization import (
    InputSynchronizer,
    WorldStateInputs,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_state_trajectory_plotter import (
    WorldStateTrajectoryPlotter,
)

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
@dataclass(kw_only=True)
@dataclass(kw_only=True)
class WorldUpdatesMimic:
    """
    Stands in for the incoming world updates, counting how they are drained and
    recording what the server had already done whenever it asked about a position.
    """

    executor: StatechartExecutor | None = None
    """
    The executor whose compiled motion statechart is observed while a run waits.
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

    def has_caught_up_with(self, *, position: StreamPosition) -> bool:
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


@dataclass(kw_only=True)
class UnserializableFailureInputSynchronizer(InputSynchronizer):
    """
    Fails while reading its input with an error that cannot be serialized.
    """

    failure: SelfInStartConditionError
    """
    The error raised while reading.
    """

    def apply(self) -> bool:
        raise self.failure


@dataclass(kw_only=True)
class InterruptingInputSynchronizer(InputSynchronizer):
    """
    Raises KeyboardInterrupt while reading its input, standing in for a process
    interrupted mid-run.
    """

    def apply(self) -> bool:
        raise KeyboardInterrupt


@dataclass(kw_only=True)
class CycleWatchingInitiatorDeparture(InputSynchronizer):
    """
    Watches the completed cycles from inside the control loop, lets the initiator of the
    run announce the statechart Giskard runs and later disappear, standing in for an
    initiator that dies in the middle of a never-ending motion.
    """

    cycle_counter: CycleCounter = None
    """
    The counter that is watched.
    """

    presence: StatechartPresence | None = None
    """
    The presence of Giskard, which hears the initiator's announcements.
    """

    initiator: Sender | None = None
    """
    The initiator that announces itself and leaves.
    """

    ticks_until_disconnect: int = 5
    """
    How many ticks to observe before the initiator leaves.
    """

    announced: bool = field(init=False, default=False)
    """
    Whether the initiator has already announced itself.
    """

    disconnected: bool = field(init=False, default=False)
    """
    Whether the initiator's announcements have already been let to stop.
    """

    def apply(self) -> bool:
        if not self.announced:
            [statechart_id] = self.presence.announced_statechart_ids
            self.presence.receive_announcement(
                announcement_message(statechart_id=statechart_id, peer=self.initiator)
            )
            self.announced = True
        if (
            not self.disconnected
            and self.cycle_counter.completed_cycles >= self.ticks_until_disconnect
        ):
            let_announcements_stop(self.presence)
            self.disconnected = True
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
        debug_output: DebugOutput | None = None,
    ) -> StatechartRunMailbox:
        """
        Offer `statechart` to the server, and start its run right away.

        :param statechart_position: How far the plan side's copy published, if it did.
        :param debug_output: What the offer asks Giskard to produce to debug the run, if
            it asks for anything.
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
                run_options=(
                    [] if debug_output is None else [debug_output.to_run_options()]
                ),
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


def create_motion_statechart(*, seconds: float = 0.5) -> Statechart:
    """
    :return: A motion statechart that ends after `seconds` of simulated time.
    """
    motion_statechart = Statechart(context=StatechartContext(world=World()))
    motion_statechart.add_node(
        node=(counter := CountSimulationTimeSeconds(seconds=seconds))
    )
    motion_statechart.add_node(node=EndMotion.when_true(node=counter))
    return motion_statechart


def unarrived_position() -> StreamPosition:
    """
    :return: A change of the plan side's world that never reaches Giskard's.
    """
    return StreamPosition(
        origin=MessageOrigin(sender=Sender(node_name="plan", process_id=1)),
        sequence_number=4,
    )


@dataclass(kw_only=True)
class MotionServerFixture:
    """
    A motion server wired to mimics, so its lifecycle can be driven from a test.
    """

    executor: StatechartExecutor
    world_updates: WorldUpdatesMimic
    publication_progress: PublicationProgressMimic
    motion_server: MotionServer
    control_loop: ControlLoop
    presence: StatechartPresence
    """
    The presence of the server, which hears the announcements of its peers.
    """

    command_publisher: RecordingCommandPublisher
    idle_input: RecordingInputSynchronizer
    control_input: RecordingInputSynchronizer
    debug_expression_publishing: DebugExpressionPublishing
    trajectory_recording: WorldStateTrajectoryRecording
    """
    The recording of :attr:`executor`, switched off until an offer asks for its plot.
    """

    cycle_counter: CycleCounter

    statechart_synchronizer: TickedSynchronizerPublishingIntoList
    """
    Publishes the changes of the motion statechart of every run.
    """

    plan_side: PlanSide
    """
    Offers statecharts to the server.
    """

    def run_offered(self, **offer_kwargs) -> StatechartRunMailbox:
        """
        Offer a statechart to the server and let it take part in the run.

        :param offer_kwargs: The arguments of :meth:`PlanSide.offer`, a motion that ends
            after half a second if they name no statechart.
        :return: What the plan side receives about the run.
        """
        offer_kwargs.setdefault("statechart", create_motion_statechart())
        mailbox = self.plan_side.offer(**offer_kwargs)
        self.motion_server.run_idle_cycle()
        return mailbox

    def end_of(self, *, mailbox: StatechartRunMailbox) -> StatechartRunEnd:
        """
        :return: The one end of its run the server sent.
        """
        [end] = mailbox.received(message_type=StatechartRunEnd)
        return end

    def error_of(
        self,
        *,
        mailbox: StatechartRunMailbox,
        message_type: type[StatechartRunRefusal] | type[StatechartRunEnd],
    ) -> Exception | None:
        """
        :return: The error the one answer of `message_type` the server sent reports,
            rebuilt; ``None`` for an end without error.
        """
        [answer] = mailbox.received(message_type=message_type)
        report = (
            answer.reason if isinstance(answer, StatechartRunRefusal) else answer.error
        )
        if report is None:
            return None
        return report.to_exception(
            statechart_id=mailbox.statechart_id,
            peer=answer.sender,
            world=self.executor.context.world,
        )

    def trajectory_plot_file(self) -> Path:
        """
        :return: Where the plot of the run that the server took part in last is
            expected.
        """
        return self.motion_server.plot_directory.goal_plot_path(
            plot_kind=GoalPlotKind.TRAJECTORY,
            goal_id=self.motion_server.run_number,
        )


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
    world_updates = WorldUpdatesMimic(executor=executor)
    publication_progress = PublicationProgressMimic()
    outgoing_world_updates = OutgoingWorldUpdates(
        world_synchronizer=publication_progress
    )
    command_publisher = RecordingCommandPublisher(world=world)
    control_input = RecordingInputSynchronizer(world=world, executor=executor)
    cycle_counter = CycleCounter()
    giskard = Sender(node_name="giskard", process_id=0)
    presence = StatechartPresence(
        node=background_node.get_node(),
        peer=giskard,
        topic_name=unique_topic(scenario="motion_server_presence"),
        clock=SteppingClock(),
    )
    control_loop = ControlLoop(
        executor=executor,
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
        presence=presence,
        executor=executor,
        control_loop=control_loop,
        world_updates=world_updates,
        outgoing_world_updates=outgoing_world_updates,
        inputs=WorldStateInputs(world=world, synchronizers=[idle_input]),
        cycle_counter=cycle_counter,
        debug_expression_publishing=debug_expression_publishing,
        trajectory_recording=trajectory_recording,
        statechart_synchronizer=statechart_synchronizer,
        plot_directory=RunPlotDirectory(path=tmp_path),
    )
    yield MotionServerFixture(
        executor=executor,
        world_updates=world_updates,
        publication_progress=publication_progress,
        motion_server=server,
        control_loop=control_loop,
        presence=presence,
        command_publisher=command_publisher,
        idle_input=idle_input,
        control_input=control_input,
        debug_expression_publishing=debug_expression_publishing,
        trajectory_recording=trajectory_recording,
        cycle_counter=cycle_counter,
        statechart_synchronizer=statechart_synchronizer,
        plan_side=PlanSide(channel=ChannelOnBus(bus=run_bus), server=giskard),
    )
    presence.stop()


# %% how a run ends


class TestRunEnd:
    """
    Every run the server takes part in ends with an answer that reflects what happened.
    """

    def test_an_offered_statechart_runs_to_its_end(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        mailbox = motion_server.run_offered()

        assert len(mailbox.received(message_type=StatechartRunAcceptance)) == 1
        assert (
            motion_server.error_of(mailbox=mailbox, message_type=StatechartRunEnd)
            is None
        )
        assert motion_server.executor.statechart.is_ended()

    def test_a_run_that_changed_the_world_names_how_far_it_published(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        """
        The initiator reads the world once the run ended, so it has to be told what to
        catch up with first.
        """
        motion_server.publication_progress.publish_one_update()
        motion_server.control_loop.command_publishers.append(
            PublishingCommandPublisher(
                publication_progress=motion_server.publication_progress
            )
        )

        mailbox = motion_server.run_offered()

        assert (
            motion_server.publication_progress.latest_published_position
            in motion_server.end_of(mailbox=mailbox).published_positions
        )

    def test_a_run_that_changed_nothing_names_only_its_statechart_position(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        """
        There is nothing to catch up with when the world published nothing, and waiting
        for a position that was already passed before the run would never return.
        """
        motion_server.publication_progress.publish_one_update()

        mailbox = motion_server.run_offered()

        assert motion_server.end_of(mailbox=mailbox).published_positions == [
            motion_server.statechart_synchronizer.latest_published_position
        ]

    def test_the_end_names_the_update_with_the_final_states(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        mailbox = motion_server.run_offered()

        last_update = from_json(
            motion_server.statechart_synchronizer.take_published()[-1]
        )
        assert last_update.position in (
            motion_server.end_of(mailbox=mailbox).published_positions
        )
        assert last_update.node_states.reports_same_states_as(
            other=ReportedNodeStates.from_statechart(
                statechart=motion_server.executor.statechart,
                tick_count=motion_server.executor.tick_count,
                position=last_update.position,
                ticking_framework=motion_server.statechart_synchronizer.ticking_framework,
            )
        )

    def test_broken_input_ends_the_run_with_its_error(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.control_loop.inputs.synchronizers = [
            FailingInputSynchronizer(world=motion_server.executor.context.world)
        ]

        mailbox = motion_server.run_offered()

        assert motion_server.end_of(
            mailbox=mailbox
        ).error.error_class_name == get_full_class_name(BrokenInputError)

    def test_the_reason_of_a_failure_is_reported(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        """
        A motion terminated by a world model modification can be run again, so the
        initiator has to be able to tell it apart from a real failure.
        """
        motion_server.control_loop.inputs.synchronizers.append(
            PendingModelChangeInjector(
                world=motion_server.executor.context.world,
                world_updates=motion_server.world_updates,
                cycles_until_model_change=5,
            )
        )

        mailbox = motion_server.run_offered(
            statechart=create_motion_statechart(seconds=1000.0)
        )

        assert (
            type(motion_server.error_of(mailbox=mailbox, message_type=StatechartRunEnd))
            is WorldModelModifiedDuringMotionError
        )

    def test_a_failure_that_cannot_be_serialized_is_reported_by_its_message(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        """
        An error holding objects of the running motion cannot travel to the initiator,
        which still has to learn what went wrong.
        """
        failure = create_error_holding_a_variable()
        motion_server.control_loop.inputs.synchronizers = [
            UnserializableFailureInputSynchronizer(
                world=motion_server.executor.context.world, failure=failure
            )
        ]

        mailbox = motion_server.run_offered()

        assert motion_server.end_of(mailbox=mailbox).error == ErrorReport(
            error_class_name=get_full_class_name(SelfInStartConditionError),
            message=str(failure),
        )

    def test_a_canceled_run_stops_the_motion(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        statechart = create_motion_statechart(seconds=1000.0)
        motion_server.control_loop.inputs.synchronizers.append(
            CycleWatchingRunCanceler(
                world=motion_server.executor.context.world,
                initiator=motion_server.plan_side,
                statechart_id=statechart.statechart_id,
            )
        )

        mailbox = motion_server.run_offered(statechart=statechart)

        assert (
            type(motion_server.error_of(mailbox=mailbox, message_type=StatechartRunEnd))
            is StatechartRunCancelledError
        )
        assert motion_server.command_publisher.stop_count >= 1


class TestCleanupAfterRun:
    """
    Whatever happens to a run, the robot is stopped.
    """

    def test_robot_is_stopped_after_a_successful_run(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.run_offered()

        assert motion_server.command_publisher.stop_count == 1

    def test_robot_is_stopped_after_a_failed_run(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.control_loop.inputs.synchronizers = [
            FailingInputSynchronizer(world=motion_server.executor.context.world)
        ]

        motion_server.run_offered()

        assert motion_server.command_publisher.stop_count == 1


# %% debug output


class TestDebugExpressions:
    """
    Each offer decides whether the debug expressions of its running nodes are published.
    """

    @pytest.mark.parametrize("publishes_expression_markers", [True, False])
    def test_the_offer_switches_publishing_its_debug_expressions(
        self, *, motion_server: MotionServerFixture, publishes_expression_markers: bool
    ) -> None:
        """
        The offer's flag overrides whatever the previous run left the marker publishing
        switched to.
        """
        publishing = motion_server.debug_expression_publishing
        publishing.publishes_markers = not publishes_expression_markers

        motion_server.run_offered(
            debug_output=DebugOutput(
                publishes_expression_markers=publishes_expression_markers
            )
        )

        assert publishing.publishes_markers is publishes_expression_markers


class TestTrajectoryPlot:
    """
    Each offer decides whether the trajectory of its run is recorded and plotted.
    """

    @pytest.mark.parametrize("plots_trajectory", [True, False])
    def test_the_offer_switches_recording_its_trajectory(
        self, *, motion_server: MotionServerFixture, plots_trajectory: bool
    ) -> None:
        """
        The offer's flag overrides whatever the previous run left the recording switched
        to.
        """
        recording = motion_server.trajectory_recording
        recording.appends_every_tick = not plots_trajectory

        motion_server.run_offered(
            debug_output=DebugOutput(plots_trajectory=plots_trajectory)
        )

        assert recording.appends_every_tick is plots_trajectory

    def test_a_run_whose_offer_asks_for_its_trajectory_plot_gets_it(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        mailbox = motion_server.run_offered(
            debug_output=DebugOutput(plots_trajectory=True)
        )

        assert motion_server.end_of(mailbox=mailbox).error is None
        assert motion_server.trajectory_plot_file().is_file()

    def test_a_run_whose_offer_does_not_ask_gets_no_trajectory_plot(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.run_offered()

        assert not motion_server.trajectory_plot_file().exists()

    def test_the_robot_is_stopped_before_the_trajectory_is_plotted(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        """
        Drawing takes long, and a robot must not keep its last command meanwhile.
        """
        plotter = StopObservingTrajectoryPlotter(
            command_publisher=motion_server.command_publisher
        )
        motion_server.trajectory_recording.plotter = plotter

        motion_server.run_offered(debug_output=DebugOutput(plots_trajectory=True))

        assert plotter.stop_count_when_plotted == 1

    def test_a_canceled_run_gets_its_trajectory_plot(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        """
        The plot is written however the run ends, so a canceled motion can be debugged.
        """
        statechart = create_motion_statechart(seconds=1000.0)
        motion_server.control_loop.inputs.synchronizers.append(
            CycleWatchingRunCanceler(
                world=motion_server.executor.context.world,
                initiator=motion_server.plan_side,
                statechart_id=statechart.statechart_id,
            )
        )

        mailbox = motion_server.run_offered(
            statechart=statechart, debug_output=DebugOutput(plots_trajectory=True)
        )

        assert (
            type(motion_server.error_of(mailbox=mailbox, message_type=StatechartRunEnd))
            is StatechartRunCancelledError
        )
        assert motion_server.trajectory_plot_file().is_file()

    def test_a_run_whose_initiator_left_gets_its_trajectory_plot(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        """
        The plot is written however the run ends, so a failed motion can be debugged.
        """
        motion_server.control_loop.inputs.synchronizers = [
            CycleWatchingInitiatorDeparture(
                world=motion_server.executor.context.world,
                cycle_counter=motion_server.cycle_counter,
                presence=motion_server.presence,
                initiator=motion_server.plan_side.sender,
            )
        ]

        mailbox = motion_server.run_offered(
            statechart=create_motion_statechart(seconds=1000.0),
            debug_output=DebugOutput(plots_trajectory=True),
        )

        assert (
            type(motion_server.error_of(mailbox=mailbox, message_type=StatechartRunEnd))
            is PeerLeftStatechartError
        )
        assert motion_server.trajectory_plot_file().is_file()

    def test_a_run_failing_before_it_compiled_gets_no_trajectory_plot(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        """
        A run that never moved has no trajectory, and must not be given the plot of the
        run before it.
        """
        motion_server.run_offered(debug_output=DebugOutput(plots_trajectory=True))
        motion_server.motion_server.world_update_timeout = 0.2

        mailbox = motion_server.run_offered(
            required_positions=[unarrived_position()],
            debug_output=DebugOutput(plots_trajectory=True),
        )

        assert len(mailbox.received(message_type=StatechartRunRefusal)) == 1
        assert not motion_server.trajectory_plot_file().exists()

    def test_a_failing_trajectory_plot_ends_the_run_without_error(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        """
        The plot is debug output, so its failure does not change what the motion did.
        """
        motion_server.trajectory_recording.plotter = FailingTrajectoryPlotter()

        mailbox = motion_server.run_offered(
            debug_output=DebugOutput(plots_trajectory=True)
        )

        assert motion_server.end_of(mailbox=mailbox).error is None

    def test_a_failing_trajectory_plot_keeps_the_server_taking_part_in_runs(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        """
        A failing plot never escapes the idle cycle, so the next run still ends.
        """
        motion_server.trajectory_recording.plotter = FailingTrajectoryPlotter()
        motion_server.run_offered(debug_output=DebugOutput(plots_trajectory=True))

        mailbox = motion_server.run_offered()

        assert motion_server.end_of(mailbox=mailbox).error is None


# %% input synchronization


class TestStateChangeAnnouncement:
    """
    Announcing a state change recomputes the forward kinematics and reaches every
    observer of the world, so it is only worth doing when an input wrote something.
    """

    def test_nothing_is_announced_when_no_input_wrote(
        self, *, init_background_node
    ) -> None:
        world = World()
        inputs = WorldStateInputs(world=world, synchronizers=[])
        recorder = StateChangeRecorder(_world=world)

        inputs.synchronize()

        assert recorder.announced_changes == 0

    def test_the_change_is_announced_when_an_input_wrote(
        self, *, init_background_node
    ) -> None:
        world = World()
        inputs = WorldStateInputs(
            world=world, synchronizers=[WritingInputSynchronizer(world=world)]
        )
        recorder = StateChangeRecorder(_world=world)

        inputs.synchronize()

        assert recorder.announced_changes == 1

    def test_the_state_is_announced_on_request_even_when_no_input_wrote(
        self, *, init_background_node
    ) -> None:
        """
        The idle loop needs this: nothing else announces while no run is going on, so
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
    ) -> None:
        motion_server.run_offered()

        applied = motion_server.control_input.applied_at_control_cycles
        assert applied == sorted(applied)
        assert applied[0] == 0
        assert applied[-1] == motion_server.executor.tick_count - 1

    def test_commands_are_published_once_per_cycle(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.run_offered()

        assert len(motion_server.command_publisher.published_velocities) == len(
            motion_server.control_input.applied_at_control_cycles
        )


class TestStopClearsCommands:
    """
    Stopping the control loop leaves no commanded motion behind.
    """

    def test_derivatives_are_zeroed(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        world = motion_server.executor.context.world
        world.state.velocities[:] = 1
        world.state.accelerations[:] = 1
        world.state.jerks[:] = 1

        motion_server.control_loop.stop()

        assert not world.state.velocities.any()
        assert not world.state.accelerations.any()
        assert not world.state.jerks.any()

    def test_publishers_are_stopped(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.control_loop.stop()

        assert motion_server.command_publisher.stop_count == 1


class TestRobotIsStoppedOnInterrupt:
    """
    A KeyboardInterrupt (raised when the process is asked to shut down) always stops the
    robot before it is allowed to propagate, whether it arrives while idle or mid-run.
    """

    def test_the_robot_is_stopped_when_interrupted_while_idle(
        self, *, motion_server: MotionServerFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def raise_keyboard_interrupt() -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr(
            motion_server.motion_server, "run_idle_cycle", raise_keyboard_interrupt
        )

        with pytest.raises(KeyboardInterrupt):
            motion_server.motion_server.live()

        assert motion_server.command_publisher.stop_count == 1

    def test_the_robot_is_stopped_when_interrupted_during_a_run(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.control_loop.inputs.synchronizers = [
            InterruptingInputSynchronizer(world=motion_server.executor.context.world)
        ]

        with pytest.raises(KeyboardInterrupt):
            motion_server.run_offered()

        assert motion_server.command_publisher.stop_count == 1


# %% idle loop


class TestIdleLoop:
    """
    While waiting for a run, Giskard keeps its world in sync with the outside.
    """

    def test_world_updates_of_other_processes_are_applied(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.motion_server.run_idle_cycle()

        assert motion_server.world_updates.applied_batches == 1

    def test_the_state_change_is_announced_to_the_observers_of_the_world(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        """
        The idle loop hands the published state to the world callbacks instead of
        calling a publisher itself, so every observer of the world sees it.
        """
        recorder = StateChangeRecorder(_world=motion_server.executor.context.world)

        motion_server.motion_server.run_idle_cycle()

        assert recorder.announced_changes == 1

    def test_inputs_are_read(self, *, motion_server: MotionServerFixture) -> None:
        motion_server.motion_server.run_idle_cycle()

        assert len(motion_server.idle_input.applied_at_control_cycles) == 1

    def test_one_cycle_is_counted_per_idle_cycle(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.motion_server.run_idle_cycle()
        motion_server.motion_server.run_idle_cycle()

        assert motion_server.cycle_counter.completed_cycles == 2

    def test_nothing_happens_while_the_world_is_being_modified(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        with motion_server.executor.context.world.modify_world():
            motion_server.motion_server.run_idle_cycle()

        assert motion_server.cycle_counter.completed_cycles == 0
        assert motion_server.world_updates.applied_batches == 0


class TestCycleCountingDuringRuns:
    """
    The cycle counter keeps counting while a run goes on, so an observer waiting for the
    server to make progress is never blocked by a motion that only ends on cancel.
    """

    def test_cycles_are_counted_during_a_run(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.run_offered()

        control_cycles = len(motion_server.control_input.applied_at_control_cycles)
        assert control_cycles > 1
        assert motion_server.cycle_counter.completed_cycles == 1 + control_cycles

    def test_cycles_are_counted_while_a_run_never_ends_on_its_own(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        """
        A run without an end motion only stops on cancel; an observer must still see
        progress while it goes on.
        """
        statechart = create_motion_statechart(seconds=1000.0)
        canceler = CycleWatchingRunCanceler(
            world=motion_server.executor.context.world,
            initiator=motion_server.plan_side,
            statechart_id=statechart.statechart_id,
        )
        motion_server.control_loop.inputs.synchronizers.append(canceler)

        motion_server.run_offered(statechart=statechart)

        assert (
            motion_server.cycle_counter.completed_cycles >= canceler.cycles_until_cancel
        )


class TestWorldUpdatesDuringRuns:
    """
    State updates of other processes are applied while a run goes on, but a model
    modification invalidates the compiled motion statechart, so it terminates the motion
    instead of being applied under it.
    """

    def test_state_updates_are_applied_once_per_control_cycle(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.run_offered()

        control_cycles = len(motion_server.control_input.applied_at_control_cycles)
        assert control_cycles > 1
        assert (
            motion_server.world_updates.applied_state_update_batches == control_cycles
        )

    def test_the_whole_buffer_is_not_applied_while_a_run_goes_on(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.run_offered()

        assert motion_server.world_updates.applied_batches == 1

    def test_a_pending_model_change_terminates_the_run(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        injector = PendingModelChangeInjector(
            world=motion_server.executor.context.world,
            world_updates=motion_server.world_updates,
            cycles_until_model_change=5,
        )
        motion_server.control_loop.inputs.synchronizers.append(injector)

        motion_server.run_offered(statechart=create_motion_statechart(seconds=1000.0))

        assert (
            len(motion_server.control_input.applied_at_control_cycles)
            == injector.cycles_until_model_change
        )

    def test_the_buffered_modification_is_applied_by_the_next_idle_cycle(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.control_loop.inputs.synchronizers.append(
            PendingModelChangeInjector(
                world=motion_server.executor.context.world,
                world_updates=motion_server.world_updates,
                cycles_until_model_change=5,
            )
        )
        motion_server.run_offered(statechart=create_motion_statechart(seconds=1000.0))
        assert motion_server.world_updates.has_pending_model_change

        motion_server.motion_server.run_idle_cycle()

        assert not motion_server.world_updates.has_pending_model_change


# %% waiting for the world the statechart was built on


class TestWaitingForTheWorldOfTheInitiator:
    """
    An offered statechart refers to a world its initiator already changed, so Giskard
    runs it only once that change reached the world it controls.
    """

    def test_an_offer_that_requires_nothing_is_not_delayed(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        mailbox = motion_server.run_offered()

        assert motion_server.end_of(mailbox=mailbox).error is None
        assert motion_server.world_updates.awaited_positions == []

    def test_an_offer_waits_until_the_change_it_requires_arrived(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.world_updates.drains_until_caught_up = 3
        position = unarrived_position()

        mailbox = motion_server.run_offered(required_positions=[position])

        assert motion_server.end_of(mailbox=mailbox).error is None
        assert motion_server.world_updates.awaited_positions[0] == position
        assert (
            motion_server.world_updates.applied_batches
            == motion_server.world_updates.drains_until_caught_up
        )

    def test_the_statechart_is_not_compiled_before_the_change_arrived(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        """
        Compiling resolves the entities the statechart refers to against the world, so a
        statechart compiled too early would refer to entities the change was supposed to
        bring.
        """
        motion_server.world_updates.drains_until_caught_up = 3

        motion_server.run_offered(required_positions=[unarrived_position()])

        waiting_rounds = len(motion_server.world_updates.awaited_positions)
        assert waiting_rounds > 0, "the run did not wait at all"
        assert (
            motion_server.world_updates.compiled_while_waiting
            == [False] * waiting_rounds
        )

    def test_a_change_that_never_arrives_refuses_the_offer(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        """
        An offer whose required change does not arrive in time is refused with an error
        that names the change.
        """
        motion_server.motion_server.world_update_timeout = 0.2
        position = unarrived_position()

        mailbox = motion_server.run_offered(required_positions=[position])

        error = motion_server.error_of(
            mailbox=mailbox, message_type=StatechartRunRefusal
        )
        assert type(error) is RequiredWorldUpdateNotReceivedError
        assert error.publisher_name == position.origin.sender.node_name
        assert error.awaited_sequence_number == position.sequence_number

    def test_a_change_that_cannot_be_applied_refuses_the_offer_at_once(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        """
        An offer whose required change cannot be applied is refused without waiting for
        the timeout.
        """
        position = unarrived_position()
        motion_server.world_updates.divergences[position.origin] = (
            DivergedFromPublisherError(
                position=StreamPosition(origin=position.origin, sequence_number=2)
            )
        )
        motion_server.motion_server.world_update_timeout = 5.0

        mailbox = motion_server.run_offered(required_positions=[position])

        assert (
            type(
                motion_server.error_of(
                    mailbox=mailbox, message_type=StatechartRunRefusal
                )
            )
            is RequiredWorldUpdateNotAppliedError
        )


# %% the initiator of the run leaving


class TestInitiatorDeparture:
    """
    A run outlives its initiator for as long as nobody notices, which leaves the robot
    executing a plan nobody waits for, so a run whose initiator left is stopped.
    """

    def test_a_run_whose_initiator_leaves_mid_motion_is_stopped(
        self, *, motion_server: MotionServerFixture
    ) -> None:
        motion_server.control_loop.inputs.synchronizers = [
            CycleWatchingInitiatorDeparture(
                world=motion_server.executor.context.world,
                cycle_counter=motion_server.cycle_counter,
                presence=motion_server.presence,
                initiator=motion_server.plan_side.sender,
            )
        ]

        mailbox = motion_server.run_offered(
            statechart=create_motion_statechart(seconds=1000.0)
        )

        error = motion_server.error_of(mailbox=mailbox, message_type=StatechartRunEnd)
        assert type(error) is PeerLeftStatechartError
        assert error.peers == [motion_server.plan_side.sender]
        assert motion_server.command_publisher.stop_count == 1
