"""
Tests that one statechart runs in the processes of three frameworks together: the
process that built it offers it, the others take part once they compiled their copies,
and all of them start, end, fail and cancel together.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta
from uuid import uuid4

import pytest

from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.data_types import Framework, LifeCycleValue, ObservationStateValue
from cramph.exceptions import (
    MissingPeersError,
    MissingRunInitiatorError,
    ParticipantBusyError,
    PeerFailedError,
    PeerLeftStatechartError,
    RequiredChangesNotReceivedError,
    SeveralPeersOfOneFrameworkError,
    StatechartRunCancelledError,
    StatechartRunChannelFailedError,
    StatechartRunEndsMissingError,
    StatechartRunNotStartedError,
)
from cramph.executor import RealTimePacer, StatechartExecutor
from cramph.node import EndStatechart, StatechartNode
from cramph.nodes_for_testing import NodeSucceedingOnObservingTrue
from cramph.statechart import Statechart
from cramph.statechart_run import (
    ErrorReport,
    FrameworkRunOptions,
    InitiatingStatechartExecutor,
    StatechartRunCancellation,
    StatechartRunEnd,
    StatechartRunInitiator,
    StatechartRunInterruption,
    StatechartRunMailbox,
    StatechartRunParticipant,
    StatechartRunRefusal,
    StatechartRunStart,
)
from krrood.utils import get_full_class_name
from krrood_synchronization.messages import Sender
from semantic_digital_twin.world import World

from ..dataset.statechart_run_mimics import (
    ChannelFailingAfterAMessage,
    ChannelOnBus,
    FailureHoldingAnUnserializableObject,
    FailureNeedingTwoArguments,
    NodeFailingWhenStarted,
    ParticipantFailingAfterItsStepSucceeded,
    ParticipantFailingAndPublishingBeyondWhatArrives,
    ParticipantFailingToPrepare,
    ParticipantFailingToReleaseItsRun,
    ParticipantNotSayingItsRunEnded,
    ParticipantPreparingNothing,
    ParticipantPublishingBeyondWhatArrives,
    ParticipantRecordingItsCopyWhenPrepared,
    ParticipantRecordingItsRunOptions,
    PreparationFailure,
    ReleaseFailure,
    PresenceNamingDepartedPeers,
    RunFailure,
    StatechartRunBus,
    StatechartUpdateBus,
    TickedSynchronizerOnBus,
    TickedSynchronizerReceivingLate,
    TickingParticipantOfAnotherProcess,
    offer_of,
)
from ...krrood_synchronization_test.dataset.waiting import wait_until

# %% the processes of three frameworks


@dataclass(kw_only=True)
class Process:
    """
    The process of one framework, with the executor ticking its copy.
    """

    framework: Framework
    """
    The framework of the process.
    """

    sender: Sender
    """
    The peer the process is.
    """

    channel: ChannelOnBus
    """
    Carries the messages of runs to the other processes.
    """

    synchronizer: TickedSynchronizerOnBus
    """
    Keeps the copy of the process in step.
    """

    executor: StatechartExecutor
    """
    Ticks the nodes of :attr:`framework`.
    """

    presence: PresenceNamingDepartedPeers = field(
        default_factory=PresenceNamingDepartedPeers
    )
    """
    Tells which peers left.
    """

    @property
    def statechart(self) -> Statechart:
        """
        The copy of this process.
        """
        return self.synchronizer.statechart

    def node_named(self, *, name: str) -> StatechartNode:
        """
        :return: The node of the copy of this process called `name`.
        """
        [node] = [node for node in self.statechart.nodes if node.name == name]
        return node


@dataclass(kw_only=True)
class Processes:
    """
    The processes of several frameworks, connected as by the topics of ROS.
    """

    run_bus: StatechartRunBus = field(default_factory=StatechartRunBus)
    """
    Carries the messages of runs.
    """

    update_bus: StatechartUpdateBus = field(default_factory=StatechartUpdateBus)
    """
    Carries the updates of the copies.
    """

    stopped: threading.Event = field(default_factory=threading.Event)
    """
    Set to stop every participant serving offers.
    """

    serving_threads: list[threading.Thread] = field(default_factory=list)
    """
    The thread of every participant serving offers.
    """

    def start_process(
        self,
        *,
        framework: Framework,
        process_id: int,
        synchronizer_type: type[TickedSynchronizerOnBus] = TickedSynchronizerOnBus,
    ) -> Process:
        """
        :return: A process of `framework`, ticking 100 times a second.
        """
        sender = Sender(node_name=f"{framework.value} process", process_id=process_id)
        synchronizer = synchronizer_type(sender=sender, bus=self.update_bus)
        context = StatechartContext(
            world=World(), framework=framework, tick_duration=0.01
        )
        return Process(
            framework=framework,
            sender=sender,
            channel=ChannelOnBus(bus=self.run_bus),
            synchronizer=synchronizer,
            executor=StatechartExecutor(
                context=context, extensions=[synchronizer], pacer=RealTimePacer()
            ),
        )

    def serve(
        self,
        *,
        framework: Framework,
        process_id: int,
        participant_type: type[TickingParticipantOfAnotherProcess] = (
            TickingParticipantOfAnotherProcess
        ),
    ) -> tuple[Process, StatechartRunParticipant]:
        """
        :return: A process of `framework` taking part in every offered run on a thread
            of its own, and its participant.
        """
        process = self.start_process(framework=framework, process_id=process_id)
        participant = participant_type(
            sender=process.sender,
            framework=framework,
            channel=process.channel,
            presence=process.presence,
            executor=process.executor,
            synchronizer=process.synchronizer,
            start_timeout=timedelta(seconds=5),
        )
        thread = threading.Thread(
            target=participant.serve,
            kwargs=dict(stopped=self.stopped, poll_interval=timedelta(seconds=0.01)),
            daemon=True,
        )
        thread.start()
        self.serving_threads.append(thread)
        return process, participant

    def stop(self) -> None:
        """
        Stop every participant serving offers.
        """
        self.stopped.set()
        for thread in self.serving_threads:
            thread.join(timeout=5)


@pytest.fixture
def processes() -> Processes:
    """
    :return: Processes connected to each other, whose participants stop after the test.
    """
    connected = Processes()
    yield connected
    connected.stop()


def initiator_of(
    *, process: Process, end_timeout: timedelta = timedelta(seconds=1)
) -> StatechartRunInitiator:
    """
    :param end_timeout: How long the initiator waits for the ends of the runs.
    :return: The initiator of the runs of `process`, waiting a second for answers.
    """
    return StatechartRunInitiator(
        sender=process.sender,
        channel=process.channel,
        presence=process.presence,
        synchronizer=process.synchronizer,
        answer_timeout=timedelta(seconds=1),
        end_timeout=end_timeout,
    )


def compile_steps(
    *, executor: StatechartExecutor, steps: list[StatechartNode] | None = None
) -> Statechart:
    """
    Compile, with `executor`, a sequence of a step of RoboKudo, a step of Segmind and a
    step of the framework of `executor`, followed by the end of the statechart.

    :param steps: The steps of the sequence instead.
    :return: The compiled statechart.
    """
    statechart = Statechart(context=executor.context)
    sequence = Sequence(
        name="steps",
        nodes=steps
        or [
            NodeSucceedingOnObservingTrue(
                name="perception step",
                observation=ObservationStateValue.TRUE,
                ticking_framework=Framework.ROBOKUDO,
            ),
            NodeSucceedingOnObservingTrue(
                name="segmentation step",
                observation=ObservationStateValue.TRUE,
                ticking_framework=Framework.SEGMIND,
            ),
            NodeSucceedingOnObservingTrue(
                name="plan step", observation=ObservationStateValue.TRUE
            ),
        ],
    )
    statechart.add_node(node=sequence)
    end = EndStatechart()
    statechart.add_node(node=end)
    end.start_condition = sequence.is_succeeded
    executor.compile(statechart=statechart)
    return statechart


# %% running together


def test_three_frameworks_run_a_statechart_to_its_end(processes: Processes) -> None:
    perception, _ = processes.serve(framework=Framework.ROBOKUDO, process_id=2)
    segmentation, _ = processes.serve(framework=Framework.SEGMIND, process_id=3)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=plan.executor)

    initiator_of(process=plan).run(executor=plan.executor)

    assert plan.statechart.is_ended()
    assert [
        plan.node_named(name=name).life_cycle_state
        for name in ("steps", "perception step", "segmentation step", "plan step")
    ] == [LifeCycleValue.SUCCEEDED] * 4


def test_each_peer_ticks_the_steps_of_its_framework(processes: Processes) -> None:
    perception, _ = processes.serve(framework=Framework.ROBOKUDO, process_id=2)
    processes.serve(framework=Framework.SEGMIND, process_id=3)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=plan.executor)

    initiator_of(process=plan).run(executor=plan.executor)

    assert perception.node_named(name="perception step").is_ticked_by(
        framework=Framework.ROBOKUDO
    )
    assert not perception.node_named(name="plan step").is_ticked_by(
        framework=Framework.ROBOKUDO
    )


def test_the_initiator_holds_the_last_states_every_peer_published(
    processes: Processes,
) -> None:
    perception, _ = processes.serve(framework=Framework.ROBOKUDO, process_id=2)
    segmentation, _ = processes.serve(framework=Framework.SEGMIND, process_id=3)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=plan.executor)

    initiator_of(process=plan).run(executor=plan.executor)

    for peer in (perception, segmentation):
        assert plan.synchronizer.has_caught_up_with(
            position=peer.synchronizer.latest_published_position
        )


# %% before the run starts


def test_a_peer_starts_none_of_its_nodes_before_the_run_starts(
    processes: Processes,
) -> None:
    _, perception = processes.serve(
        framework=Framework.ROBOKUDO,
        process_id=2,
        participant_type=ParticipantRecordingItsCopyWhenPrepared,
    )
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    statechart = Statechart(context=plan.executor.context)
    step = NodeSucceedingOnObservingTrue(
        name="perception step",
        observation=ObservationStateValue.TRUE,
        ticking_framework=Framework.ROBOKUDO,
    )
    statechart.add_node(node=step)
    end = EndStatechart()
    statechart.add_node(node=end)
    end.start_condition = step.is_succeeded
    plan.executor.compile(statechart=statechart)

    initiator_of(process=plan).run(executor=plan.executor)

    assert (
        perception.life_cycle_states_when_prepared["perception step"]
        == LifeCycleValue.NOT_STARTED
    )


# %% peers that do not take part


def test_a_framework_without_a_peer_keeps_the_run_from_starting(
    processes: Processes,
) -> None:
    processes.serve(framework=Framework.ROBOKUDO, process_id=2)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=plan.executor)

    with pytest.raises(MissingPeersError) as raised:
        initiator_of(process=plan).run(executor=plan.executor)

    assert raised.value.frameworks == [Framework.SEGMIND]


def test_two_peers_of_one_framework_keep_the_run_from_starting(
    processes: Processes,
) -> None:
    processes.serve(framework=Framework.ROBOKUDO, process_id=2)
    processes.serve(framework=Framework.ROBOKUDO, process_id=4)
    processes.serve(framework=Framework.SEGMIND, process_id=3)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=plan.executor, steps=[endless_perception_step()])

    with pytest.raises(SeveralPeersOfOneFrameworkError) as raised:
        initiator_of(process=plan).run(executor=plan.executor)

    assert raised.value.framework == Framework.ROBOKUDO


def test_the_error_a_peer_refuses_an_offer_with_is_raised(
    processes: Processes,
) -> None:
    processes.serve(
        framework=Framework.ROBOKUDO,
        process_id=2,
        participant_type=ParticipantFailingToPrepare,
    )
    processes.serve(framework=Framework.SEGMIND, process_id=3)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=plan.executor)

    with pytest.raises(PreparationFailure):
        initiator_of(process=plan).run(executor=plan.executor)


def test_a_refused_run_lets_the_peers_that_took_part_go(
    processes: Processes,
) -> None:
    processes.serve(
        framework=Framework.ROBOKUDO,
        process_id=2,
        participant_type=ParticipantFailingToPrepare,
    )
    _, segmentation = processes.serve(framework=Framework.SEGMIND, process_id=3)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=plan.executor)

    with pytest.raises(PreparationFailure):
        initiator_of(process=plan).run(executor=plan.executor)

    assert wait_until(condition=lambda: not segmentation.is_busy)


# %% failing and leaving during the run


def test_the_error_a_peer_fails_its_run_with_is_raised(processes: Processes) -> None:
    processes.serve(framework=Framework.ROBOKUDO, process_id=2)
    processes.serve(framework=Framework.SEGMIND, process_id=3)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(
        executor=plan.executor,
        steps=[
            NodeFailingWhenStarted(
                name="failing perception step", ticking_framework=Framework.ROBOKUDO
            ),
            NodeSucceedingOnObservingTrue(
                name="segmentation step",
                observation=ObservationStateValue.TRUE,
                ticking_framework=Framework.SEGMIND,
            ),
        ],
    )

    with pytest.raises(RunFailure) as raised:
        initiator_of(process=plan).run(executor=plan.executor)

    assert raised.value.node_name == "failing perception step"


def test_a_failed_run_raises_once_the_final_changes_of_the_peer_arrived(
    processes: Processes,
) -> None:
    processes.serve(
        framework=Framework.ROBOKUDO,
        process_id=2,
        participant_type=ParticipantFailingAfterItsStepSucceeded,
    )
    plan = processes.start_process(
        framework=Framework.CORAPLEX,
        process_id=1,
        synchronizer_type=TickedSynchronizerReceivingLate,
    )
    compile_steps(
        executor=plan.executor,
        steps=[
            NodeSucceedingOnObservingTrue(
                name="perception step",
                observation=ObservationStateValue.TRUE,
                ticking_framework=Framework.ROBOKUDO,
            ),
            NodeSucceedingOnObservingTrue(
                name="plan step", observation=ObservationStateValue.FALSE
            ),
        ],
    )

    with pytest.raises(RunFailure):
        initiator_of(process=plan, end_timeout=timedelta(seconds=5)).run(
            executor=plan.executor
        )

    assert (
        plan.node_named(name="perception step").life_cycle_state
        == LifeCycleValue.SUCCEEDED
    )


def test_a_failed_run_whose_final_changes_never_arrive_raises_the_error_of_the_peer(
    processes: Processes,
) -> None:
    processes.serve(
        framework=Framework.ROBOKUDO,
        process_id=2,
        participant_type=ParticipantFailingAndPublishingBeyondWhatArrives,
    )
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=plan.executor, steps=[endless_perception_step()])

    with pytest.raises(RunFailure):
        initiator_of(process=plan, end_timeout=timedelta(seconds=0.2)).run(
            executor=plan.executor
        )


@pytest.mark.parametrize(
    "participant_type, error_type",
    [
        (ParticipantFailingAndPublishingBeyondWhatArrives, RunFailure),
        (ParticipantPublishingBeyondWhatArrives, RequiredChangesNotReceivedError),
    ],
)
def test_changes_that_never_arrive_are_waited_for_only_once(
    processes: Processes,
    participant_type: type[TickingParticipantOfAnotherProcess],
    error_type: type[Exception],
) -> None:
    processes.serve(
        framework=Framework.ROBOKUDO, process_id=2, participant_type=participant_type
    )
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=plan.executor, steps=[perception_step()])
    initiator = initiator_of(process=plan, end_timeout=timedelta(seconds=2))

    started_at = time.monotonic()
    with pytest.raises(error_type):
        initiator.run(executor=plan.executor)

    assert time.monotonic() - started_at < 2 * initiator.end_timeout.total_seconds()


def test_a_failed_run_is_cancelled_for_every_other_peer(processes: Processes) -> None:
    processes.serve(framework=Framework.ROBOKUDO, process_id=2)
    _, segmentation = processes.serve(framework=Framework.SEGMIND, process_id=3)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(
        executor=plan.executor,
        steps=[
            NodeFailingWhenStarted(
                name="failing perception step", ticking_framework=Framework.ROBOKUDO
            ),
            NodeSucceedingOnObservingTrue(
                name="segmentation step",
                observation=ObservationStateValue.FALSE,
                ticking_framework=Framework.SEGMIND,
            ),
        ],
    )

    with pytest.raises(RunFailure):
        initiator_of(process=plan).run(executor=plan.executor)

    assert wait_until(condition=lambda: not segmentation.is_busy)


def test_a_peer_that_left_before_its_run_ended_stops_the_run(
    processes: Processes,
) -> None:
    perception, _ = processes.serve(framework=Framework.ROBOKUDO, process_id=2)
    processes.serve(framework=Framework.SEGMIND, process_id=3)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(
        executor=plan.executor,
        steps=[endless_perception_step()],
    )
    plan.presence.departed = [perception.sender]

    with pytest.raises(PeerLeftStatechartError) as raised:
        initiator_of(process=plan).run(executor=plan.executor)

    assert raised.value.peers == [perception.sender]


# %% a process that no longer receives messages


def test_an_initiator_that_no_longer_receives_messages_fails_its_run(
    processes: Processes,
) -> None:
    _, perception = processes.serve(framework=Framework.ROBOKUDO, process_id=2)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=plan.executor, steps=[endless_perception_step()])
    plan.channel.has_stopped_receiving = True

    with pytest.raises(StatechartRunChannelFailedError):
        initiator_of(process=plan).run(executor=plan.executor)

    assert wait_until(condition=lambda: not perception.is_busy)


def test_a_channel_failing_while_the_ends_are_awaited_fails_the_run_at_once(
    processes: Processes,
) -> None:
    processes.serve(
        framework=Framework.ROBOKUDO,
        process_id=2,
        participant_type=ParticipantNotSayingItsRunEnded,
    )
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=plan.executor, steps=[perception_step()])
    plan.channel = ChannelFailingAfterAMessage(
        bus=processes.run_bus,
        last_message_type=StatechartRunStart,
        delay=timedelta(seconds=1),
    )
    initiator = initiator_of(process=plan, end_timeout=timedelta(seconds=5))

    started_at = time.monotonic()
    with pytest.raises(StatechartRunChannelFailedError):
        initiator.run(executor=plan.executor)

    assert plan.statechart.is_ended()
    assert time.monotonic() - started_at < initiator.end_timeout.total_seconds()


def test_a_channel_failing_while_a_run_is_cancelled_ends_the_cancellation_at_once(
    processes: Processes,
) -> None:
    _, perception = processes.serve(
        framework=Framework.ROBOKUDO,
        process_id=2,
        participant_type=ParticipantNotSayingItsRunEnded,
    )
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=plan.executor, steps=[endless_perception_step()])
    plan.channel = ChannelFailingAfterAMessage(
        bus=processes.run_bus, last_message_type=StatechartRunCancellation
    )
    initiator = initiator_of(process=plan, end_timeout=timedelta(seconds=5))
    with ThreadPoolExecutor(max_workers=1) as pool:
        run = pool.submit(initiator.run, executor=plan.executor)
        assert wait_until(condition=lambda: perception.is_busy)

        cancelled_at = time.monotonic()
        initiator.cancel()
        with pytest.raises(StatechartRunCancelledError):
            run.result(timeout=10)

    assert time.monotonic() - cancelled_at < initiator.end_timeout.total_seconds()


def test_a_participant_that_no_longer_receives_messages_fails_its_run(
    processes: Processes,
) -> None:
    perception = processes.start_process(framework=Framework.ROBOKUDO, process_id=2)
    interruption = StatechartRunInterruption(
        mailbox=StatechartRunMailbox(statechart_id=uuid4(), receiver=perception.sender),
        presence=perception.presence,
        channel=perception.channel,
        initiator=Sender(node_name="plan", process_id=1),
    )
    interruption.raise_if_interrupted()

    perception.channel.has_stopped_receiving = True

    with pytest.raises(StatechartRunChannelFailedError):
        interruption.raise_if_interrupted()


# %% a run that ends otherwise


def test_a_participant_that_fails_to_release_its_run_fails_the_run_and_takes_offers_again(
    processes: Processes,
) -> None:
    """
    The participant reports the error of releasing its run and does not stay busy.
    """
    _, perception = processes.serve(
        framework=Framework.ROBOKUDO,
        process_id=2,
        participant_type=ParticipantFailingToReleaseItsRun,
    )
    processes.serve(framework=Framework.SEGMIND, process_id=3)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=plan.executor)

    with pytest.raises(ReleaseFailure):
        initiator_of(process=plan).run(executor=plan.executor)

    assert wait_until(condition=lambda: not perception.is_busy)


def test_a_run_whose_peer_never_says_it_ended_raises_the_missing_ends(
    processes: Processes,
) -> None:
    processes.serve(
        framework=Framework.ROBOKUDO,
        process_id=2,
        participant_type=ParticipantNotSayingItsRunEnded,
    )
    processes.serve(framework=Framework.SEGMIND, process_id=3)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=plan.executor)

    with pytest.raises(StatechartRunEndsMissingError) as raised:
        initiator_of(process=plan, end_timeout=timedelta(seconds=0.2)).run(
            executor=plan.executor
        )

    assert [peer.process_id for peer in raised.value.peers] == [2]


def test_a_run_whose_peer_published_changes_that_never_arrive_raises_the_missing_changes(
    processes: Processes,
) -> None:
    processes.serve(
        framework=Framework.ROBOKUDO,
        process_id=2,
        participant_type=ParticipantPublishingBeyondWhatArrives,
    )
    processes.serve(framework=Framework.SEGMIND, process_id=3)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=plan.executor)

    with pytest.raises(RequiredChangesNotReceivedError):
        initiator_of(process=plan, end_timeout=timedelta(seconds=0.2)).run(
            executor=plan.executor
        )


def test_a_participant_whose_run_never_starts_reports_it(processes: Processes) -> None:
    """
    A participant that accepted an offer and hears nothing more ends with the error of
    the missing start.
    """
    process = processes.start_process(framework=Framework.ROBOKUDO, process_id=2)
    participant = ParticipantPreparingNothing(
        sender=process.sender,
        framework=Framework.ROBOKUDO,
        channel=process.channel,
        presence=process.presence,
        executor=process.executor,
        synchronizer=process.synchronizer,
        start_timeout=timedelta(seconds=0.05),
    )
    initiator = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    offer = offer_of(sender=initiator.sender)
    answers = initiator.channel.follow_run(
        statechart_id=offer.statechart_id, receiver=initiator.sender
    )
    participant.receive_offer(offer=offer)

    participant.take_part(
        offered_run=participant.take_next_offered_run(timeout=timedelta(0))
    )

    [end] = answers.received(message_type=StatechartRunEnd)
    assert end.error.error_class_name == get_full_class_name(
        StatechartRunNotStartedError
    )


def test_a_participant_waiting_for_the_start_stops_when_the_run_is_cancelled(
    processes: Processes,
) -> None:
    process = processes.start_process(framework=Framework.ROBOKUDO, process_id=2)
    participant = ParticipantPreparingNothing(
        sender=process.sender,
        framework=Framework.ROBOKUDO,
        channel=process.channel,
        presence=process.presence,
        executor=process.executor,
        synchronizer=process.synchronizer,
        start_timeout=timedelta(seconds=5),
    )
    initiator = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    offer = offer_of(sender=initiator.sender)
    answers = initiator.channel.follow_run(
        statechart_id=offer.statechart_id, receiver=initiator.sender
    )
    participant.receive_offer(offer=offer)
    initiator.channel.send(
        message=StatechartRunCancellation(
            statechart_id=offer.statechart_id, sender=initiator.sender
        )
    )

    participant.take_part(
        offered_run=participant.take_next_offered_run(timeout=timedelta(0))
    )

    [end] = answers.received(message_type=StatechartRunEnd)
    assert end.error.error_class_name == get_full_class_name(
        StatechartRunCancelledError
    )


# %% options a run gives the peer of each framework


def test_an_offer_gives_each_framework_only_its_own_run_options() -> None:
    sender = Sender(node_name="plan", process_id=1)
    options = FrameworkRunOptions(framework=Framework.ROBOKUDO, document='{"a": 1}')
    offer = offer_of(sender=sender)
    offer.run_options = [options]

    assert [
        offer.run_options_document(framework=framework)
        for framework in (Framework.ROBOKUDO, Framework.SEGMIND)
    ] == [options.document, None]


def test_the_run_options_of_a_framework_reach_its_peer(processes: Processes) -> None:
    _, perception = processes.serve(
        framework=Framework.ROBOKUDO,
        process_id=2,
        participant_type=ParticipantRecordingItsRunOptions,
    )
    _, segmentation = processes.serve(
        framework=Framework.SEGMIND,
        process_id=3,
        participant_type=ParticipantRecordingItsRunOptions,
    )
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=plan.executor)
    options = FrameworkRunOptions(framework=Framework.ROBOKUDO, document='{"a": 1}')

    initiator_of(process=plan).run(executor=plan.executor, run_options=[options])

    assert perception.run_options_document == options.document
    assert segmentation.run_options_document is None


# %% cancelling a run


def test_a_cancelled_run_raises_once_the_final_changes_of_the_peers_arrived(
    processes: Processes,
) -> None:
    perception, participant = processes.serve(
        framework=Framework.ROBOKUDO, process_id=2
    )
    plan = processes.start_process(
        framework=Framework.CORAPLEX,
        process_id=1,
        synchronizer_type=TickedSynchronizerReceivingLate,
    )
    compile_steps(executor=plan.executor, steps=[endless_perception_step()])
    initiator = initiator_of(process=plan, end_timeout=timedelta(seconds=10))
    with ThreadPoolExecutor(max_workers=1) as pool:
        run = pool.submit(initiator.run, executor=plan.executor)
        assert wait_until(condition=lambda: participant.is_busy)

        initiator.cancel()
        with pytest.raises(StatechartRunCancelledError):
            run.result(timeout=20)

    assert plan.synchronizer.has_caught_up_with(
        position=perception.synchronizer.latest_published_position
    )


def test_cancelling_a_run_stops_it_on_every_peer(processes: Processes) -> None:
    _, perception = processes.serve(framework=Framework.ROBOKUDO, process_id=2)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=plan.executor, steps=[endless_perception_step()])
    initiator = initiator_of(process=plan)
    with ThreadPoolExecutor(max_workers=1) as pool:
        run = pool.submit(initiator.run, executor=plan.executor)
        assert wait_until(condition=lambda: perception.is_busy)

        initiator.cancel()

        assert type(run.exception(timeout=5)) is StatechartRunCancelledError
    assert wait_until(condition=lambda: not perception.is_busy)


# %% an executor running its statechart through an initiator


def test_an_initiating_executor_runs_its_statechart_with_its_peers(
    processes: Processes,
) -> None:
    processes.serve(framework=Framework.ROBOKUDO, process_id=2)
    processes.serve(framework=Framework.SEGMIND, process_id=3)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    executor = InitiatingStatechartExecutor(
        context=plan.executor.context,
        initiator=initiator_of(process=plan),
        pacer=RealTimePacer(),
    )
    statechart = compile_steps(executor=executor)

    executor.execute()

    assert statechart.is_ended()
    assert [
        node.life_cycle_state
        for node in statechart.nodes
        if node.name in ("perception step", "segmentation step", "plan step")
    ] == [LifeCycleValue.SUCCEEDED] * 3


def test_an_initiating_executor_offers_its_run_options(processes: Processes) -> None:
    _, perception = processes.serve(
        framework=Framework.ROBOKUDO,
        process_id=2,
        participant_type=ParticipantRecordingItsRunOptions,
    )
    processes.serve(framework=Framework.SEGMIND, process_id=3)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    options = FrameworkRunOptions(framework=Framework.ROBOKUDO, document='{"a": 1}')
    executor = InitiatingStatechartExecutor(
        context=plan.executor.context,
        initiator=initiator_of(process=plan),
        pacer=RealTimePacer(),
        run_options=[options],
    )
    compile_steps(executor=executor)

    executor.execute()

    assert perception.run_options_document == options.document


def test_an_initiating_executor_starts_none_of_its_nodes_when_it_compiles() -> None:
    executor = InitiatingStatechartExecutor(
        context=StatechartContext(world=World(), framework=Framework.CORAPLEX)
    )

    statechart = compile_steps(executor=executor)

    assert {node.life_cycle_state for node in statechart.nodes} == {
        LifeCycleValue.NOT_STARTED
    }


def test_an_executor_without_an_initiator_cannot_run_with_peers() -> None:
    executor = InitiatingStatechartExecutor(
        context=StatechartContext(world=World(), framework=Framework.CORAPLEX)
    )
    compile_steps(executor=executor)

    with pytest.raises(MissingRunInitiatorError):
        executor.execute()


# %% errors travelling between peers


def test_an_error_that_cannot_be_rebuilt_stands_in_for_itself_as_the_failure_of_the_peer() -> (
    None
):
    sender = Sender(node_name="peer", process_id=2)
    statechart_id = uuid4()
    report = ErrorReport(
        error_class_name="no.such.module.NoSuchError", message="it failed"
    )

    error = report.to_exception(statechart_id=statechart_id, peer=sender, world=World())

    assert error == PeerFailedError(
        statechart_id=statechart_id,
        peer=sender,
        error_class_name=report.error_class_name,
        message=report.message,
    )


def test_an_error_that_cannot_be_serialized_is_reported_by_its_class_and_message() -> (
    None
):
    error = FailureHoldingAnUnserializableObject(cause=object())

    report = ErrorReport.from_exception(error=error)

    assert report == ErrorReport(
        error_class_name=get_full_class_name(type(error)), message=str(error)
    )


def test_an_error_whose_class_cannot_be_constructed_stands_in_for_itself() -> None:
    sender = Sender(node_name="peer", process_id=2)
    statechart_id = uuid4()
    report = ErrorReport.from_exception(
        error=FailureNeedingTwoArguments("first", "second")
    )

    error = report.to_exception(statechart_id=statechart_id, peer=sender, world=World())

    assert error == PeerFailedError(
        statechart_id=statechart_id,
        peer=sender,
        error_class_name=report.error_class_name,
        message=report.message,
    )


# %% what a peer received of one run


def test_a_message_that_arrives_after_the_messages_were_read_is_not_missed() -> None:
    """
    The wait ends at once for a message that arrived after the caller counted the
    messages, as one arriving between its check and its wait does.
    """
    sender = Sender(node_name="peer", process_id=2)
    mailbox = StatechartRunMailbox(statechart_id=uuid4(), receiver=sender)
    seen_messages = mailbox.message_count
    mailbox.put(
        message=StatechartRunCancellation(
            statechart_id=mailbox.statechart_id, sender=sender
        )
    )

    assert mailbox.wait_for_message(
        seen_messages=seen_messages, timeout=timedelta(seconds=5)
    )


def test_waiting_for_a_message_ends_when_none_arrives_in_time() -> None:
    sender = Sender(node_name="peer", process_id=2)
    mailbox = StatechartRunMailbox(statechart_id=uuid4(), receiver=sender)

    assert not mailbox.wait_for_message(
        seen_messages=mailbox.message_count, timeout=timedelta(seconds=0.01)
    )


# %% a busy peer


def test_a_busy_peer_refuses_another_offer(processes: Processes) -> None:
    process = processes.start_process(framework=Framework.ROBOKUDO, process_id=2)
    participant = TickingParticipantOfAnotherProcess(
        sender=process.sender,
        framework=Framework.ROBOKUDO,
        channel=process.channel,
        presence=process.presence,
        executor=process.executor,
        synchronizer=process.synchronizer,
    )
    initiator = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    first_offer = offer_of(sender=initiator.sender)
    second_offer = offer_of(sender=initiator.sender)
    answers = initiator.channel.follow_run(
        statechart_id=second_offer.statechart_id, receiver=initiator.sender
    )
    participant.receive_offer(offer=first_offer)

    participant.receive_offer(offer=second_offer)

    [refusal] = answers.received(message_type=StatechartRunRefusal)
    assert refusal.reason.error_class_name == get_full_class_name(ParticipantBusyError)


def test_an_offer_made_again_is_answered_once(processes: Processes) -> None:
    process = processes.start_process(framework=Framework.ROBOKUDO, process_id=2)
    participant = TickingParticipantOfAnotherProcess(
        sender=process.sender,
        framework=Framework.ROBOKUDO,
        channel=process.channel,
        presence=process.presence,
        executor=process.executor,
        synchronizer=process.synchronizer,
    )
    initiator = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    offer = offer_of(sender=initiator.sender)
    answers = initiator.channel.follow_run(
        statechart_id=offer.statechart_id, receiver=initiator.sender
    )
    participant.receive_offer(offer=offer)

    participant.receive_offer(offer=offer)

    assert answers.received(message_type=StatechartRunRefusal) == []
    assert participant.take_next_offered_run(timeout=timedelta(0)).offer == offer
    assert participant.take_next_offered_run(timeout=timedelta(0)) is None


def test_a_statechart_a_busy_peer_refused_runs_when_offered_again(
    processes: Processes,
) -> None:
    _, perception = processes.serve(framework=Framework.ROBOKUDO, process_id=2)
    endless_plan = processes.start_process(framework=Framework.CORAPLEX, process_id=1)
    compile_steps(executor=endless_plan.executor, steps=[endless_perception_step()])
    endless_initiator = initiator_of(process=endless_plan)
    plan = processes.start_process(framework=Framework.CORAPLEX, process_id=4)
    statechart = compile_steps(
        executor=plan.executor,
        steps=[
            NodeSucceedingOnObservingTrue(
                name="perception step",
                observation=ObservationStateValue.TRUE,
                ticking_framework=Framework.ROBOKUDO,
            )
        ],
    )
    initiator = initiator_of(process=plan)
    with ThreadPoolExecutor(max_workers=1) as pool:
        endless_run = pool.submit(endless_initiator.run, executor=endless_plan.executor)
        assert wait_until(condition=lambda: perception.is_busy)
        with pytest.raises(ParticipantBusyError):
            initiator.run(executor=plan.executor)
        endless_initiator.cancel()
        assert type(endless_run.exception(timeout=5)) is StatechartRunCancelledError
    assert wait_until(condition=lambda: not perception.is_busy)

    initiator.run(executor=plan.executor)

    assert statechart.is_ended()


# %% helpers


def perception_step() -> NodeSucceedingOnObservingTrue:
    """
    :return: A step of RoboKudo that succeeds at once.
    """
    return NodeSucceedingOnObservingTrue(
        name="perception step",
        observation=ObservationStateValue.TRUE,
        ticking_framework=Framework.ROBOKUDO,
    )


def endless_perception_step() -> NodeSucceedingOnObservingTrue:
    """
    :return: A step of RoboKudo that never ends, so a run waits until it is stopped.
    """
    return NodeSucceedingOnObservingTrue(
        name="endless perception step",
        observation=ObservationStateValue.FALSE,
        ticking_framework=Framework.ROBOKUDO,
    )
