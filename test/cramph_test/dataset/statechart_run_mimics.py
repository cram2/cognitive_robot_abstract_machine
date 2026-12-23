"""
Stand-ins for what carries the messages of a statechart run and the updates of its
copies between processes, and for the presence of the peers, so that running one
statechart with several frameworks is tested without ROS.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta
from uuid import UUID, uuid4

from typing_extensions import Any

from cramph.data_types import Framework, LifeCycleValue
from cramph.node import NodeArtifacts, StatechartNode, SucceedsOnObservingTrue
from cramph.statechart_run import (
    PeerPresence,
    RunInterruption,
    StatechartRunChannel,
    StatechartRunMessage,
    StatechartRunOffer,
    TickingParticipant,
)
from cramph.statechart_stream import TickedStatechartSynchronizer
from krrood.adapters.json_serializer import JSONData, to_json
from krrood.exceptions import DataclassException
from krrood.symbolic_math import symbolic_math as sm
from krrood_synchronization.messages import (
    Message,
    MessageOrigin,
    ReceivedMessage,
    Sender,
    StreamPosition,
)

from .statechart_stream_mimics import FloatVariableTrackerOfAnotherProcess

# %% offers of a run


def offer_of(*, sender: Sender) -> StatechartRunOffer:
    """
    :return: An offer of `sender` needing RoboKudo, of a statechart of its own.
    """
    statechart_id = uuid4()
    return StatechartRunOffer(
        statechart_id=statechart_id,
        sender=sender,
        statechart_document="{}",
        required_frameworks=[Framework.ROBOKUDO],
        statechart_position=StreamPosition(
            origin=MessageOrigin(sender=sender, model_id=statechart_id)
        ),
        required_positions=[],
    )


# %% carrying the messages of a run


@dataclass(kw_only=True)
class StatechartRunBus:
    """
    Carries every message one channel sends to the channel of every process, as a topic
    does, as the JSON a topic carries.
    """

    channels: list[ChannelOnBus] = field(default_factory=list)
    """
    The channel of every process.
    """

    def deliver(self, *, content: JSONData) -> None:
        """
        Hand `content` to every channel, the sending one included.
        """
        for channel in list(self.channels):
            channel.receive(content=json.loads(json.dumps(content)))


@dataclass(kw_only=True)
class ChannelOnBus(StatechartRunChannel):
    """
    The channel of one process, connected to the others by :attr:`bus`.
    """

    bus: StatechartRunBus
    """
    Connects the processes.
    """

    has_stopped_receiving: bool = False
    """
    Set by a test to act as if handling a message had failed.
    """

    def __post_init__(self) -> None:
        self.bus.channels.append(self)

    def _transmit(self, *, content: JSONData) -> None:
        self.bus.deliver(content=content)


@dataclass(kw_only=True)
class ChannelFailingAfterAMessage(ChannelOnBus):
    """
    Stops receiving a while after it sent a message of a given type, as a process does
    that fails to handle a message while it waits for another one.
    """

    last_message_type: type[StatechartRunMessage]
    """
    The type of the message after which the channel fails.
    """

    delay: timedelta = timedelta(seconds=0.2)
    """
    How long after that message the channel fails.
    """

    def send(self, *, message: StatechartRunMessage) -> None:
        super().send(message=message)
        if isinstance(message, self.last_message_type):
            threading.Timer(self.delay.total_seconds(), self._stop_receiving).start()

    def _stop_receiving(self) -> None:
        """
        Act as if handling a message had failed now.
        """
        self.has_stopped_receiving = True


# %% carrying the updates of the copies


@dataclass(kw_only=True)
class StatechartUpdateBus:
    """
    Carries every update a copy publishes to the synchronizers of the other processes,
    on the thread that publishes it.
    """

    synchronizers: list[TickedSynchronizerOnBus] = field(default_factory=list)
    """
    The synchronizer of every process.
    """


@dataclass(kw_only=True)
class TickedSynchronizerOnBus(TickedStatechartSynchronizer):
    """
    Publishes the updates of the copy its executor ticks to the synchronizers of the
    other processes on :attr:`bus`.
    """

    bus: StatechartUpdateBus
    """
    Connects the processes.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        self.bus.synchronizers.append(self)

    def publish(self, *, message: Message) -> None:
        with self.numbering_as_next(message=message):
            content = json.loads(json.dumps(to_json(message)))
        for synchronizer in list(self.bus.synchronizers):
            if synchronizer is self:
                continue
            received = ReceivedMessage.from_json(content=content)
            synchronizer.record_received(position=received.position)
            synchronizer.receive(received=received)


@dataclass(kw_only=True)
class TickedSynchronizerReceivingLate(TickedSynchronizerOnBus):
    """
    Receives every update later than the messages of the run, as a process does whose
    node is busy.
    """

    delay: timedelta = timedelta(seconds=0.1)
    """
    How long each update waits after the one before it.
    """

    _receiving_thread: ThreadPoolExecutor = field(
        init=False, default_factory=lambda: ThreadPoolExecutor(max_workers=1)
    )
    """
    Receives the updates in the order they were published.
    """

    def receive(self, *, received: ReceivedMessage) -> None:
        self._receiving_thread.submit(self._receive_late, received=received)

    def _receive_late(self, *, received: ReceivedMessage) -> None:
        """
        Receive `received` once :attr:`delay` passed.
        """
        time.sleep(self.delay.total_seconds())
        super().receive(received=received)


# %% the presence of the peers


@dataclass(kw_only=True)
class PresenceNamingDepartedPeers(PeerPresence):
    """
    Tells that the peers in :attr:`departed` left every statechart, and that every other
    peer stays.
    """

    departed: list[Sender] = field(default_factory=list)
    """
    The peers that left.
    """

    announced_statechart_ids: set[UUID] = field(default_factory=set)
    """
    The statecharts announced now.
    """

    def start_announcing(self, *, statechart_id: UUID) -> None:
        self.announced_statechart_ids.add(statechart_id)

    def stop_announcing(self, *, statechart_id: UUID) -> None:
        self.announced_statechart_ids.discard(statechart_id)

    def departed_peers(self, *, statechart_id: UUID) -> list[Sender]:
        return list(self.departed)


# %% participants of another process


@dataclass(kw_only=True)
class NeverInterrupted(RunInterruption):
    """
    Lets a run go on until its statechart ended.
    """

    def raise_if_interrupted(self) -> None:
        pass


@dataclass(kw_only=True)
class TickingParticipantOfAnotherProcess(TickingParticipant):
    """
    Reads the statechart of an offer as a process that holds none of the variables of
    the offering one, although the test runs every peer in one process.
    """

    def _reading_kwargs(self) -> dict[str, Any]:
        return {
            **super()._reading_kwargs(),
            **FloatVariableTrackerOfAnotherProcess().create_kwargs(),
        }


@dataclass(kw_only=True)
class ParticipantRecordingItsRunOptions(TickingParticipantOfAnotherProcess):
    """
    Keeps the document of the run options the last offer it prepared gave its
    framework.
    """

    run_options_document: str | None = field(init=False, default=None)
    """
    The document of the run options of the last prepared offer for this participant's
    framework; ``None`` if it gave none.
    """

    def prepare(self, *, offer: StatechartRunOffer) -> None:
        self.run_options_document = offer.run_options_document(framework=self.framework)
        super().prepare(offer=offer)


@dataclass(kw_only=True)
class ParticipantRecordingItsCopyWhenPrepared(TickingParticipantOfAnotherProcess):
    """
    Keeps the life cycle state of every node of its copy as it was once prepared,
    before the run started.
    """

    life_cycle_states_when_prepared: dict[str, LifeCycleValue] = field(
        init=False, default_factory=dict
    )
    """
    The life cycle state of each node of the last prepared copy, by node name.
    """

    def prepare(self, *, offer: StatechartRunOffer) -> None:
        super().prepare(offer=offer)
        self.life_cycle_states_when_prepared = {
            node.name: node.life_cycle_state
            for node in self.synchronizer.statechart.nodes
        }


@dataclass(kw_only=True)
class PreparationFailure(DataclassException):
    """
    The error a participant that cannot prepare its copy fails with.
    """

    def error_message(self) -> str:
        return "The copy could not be prepared."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class ParticipantFailingToPrepare(TickingParticipantOfAnotherProcess):
    """
    Cannot prepare the copy of any statechart it is offered.
    """

    def prepare(self, *, offer: StatechartRunOffer) -> None:
        raise PreparationFailure()


@dataclass(kw_only=True)
class RunFailure(DataclassException):
    """
    The error a node fails a run with.
    """

    node_name: str
    """
    The node that failed.
    """

    def error_message(self) -> str:
        return f"{self.node_name} failed."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class FailureHoldingAnUnserializableObject(DataclassException):
    """
    An error that cannot be serialized, as one holding an expression cannot.
    """

    cause: object
    """
    What caused the failure, of a type the serializer does not know.
    """

    def error_message(self) -> str:
        return "Something failed that cannot be serialized."

    def suggest_correction(self) -> str:
        return ""


class FailureNeedingTwoArguments(Exception):
    """
    An error that can be serialized but not rebuilt, because it does not take a single
    message.
    """

    def __init__(self, first: str, second: str) -> None:
        """
        :param first: The first part of what failed.
        :param second: The second part of what failed.
        """
        super().__init__(first, second)


@dataclass(eq=False, repr=False, kw_only=True)
class NodeFailingWhenStarted(SucceedsOnObservingTrue, StatechartNode):
    """
    Raises :class:`RunFailure` once it starts.
    """

    def build_artifacts(self) -> NodeArtifacts:
        return NodeArtifacts(observation=sm.Scalar.const_true())

    def on_start(self) -> None:
        raise RunFailure(node_name=self.name)


# %% participants that end their part in the run in another way


@dataclass(kw_only=True)
class ParticipantPreparingNothing(TickingParticipantOfAnotherProcess):
    """
    Accepts every offer without reading its statechart, and runs nothing.
    """

    def prepare(self, *, offer: StatechartRunOffer) -> None:
        pass

    def run(self, *, interruption: RunInterruption) -> None:
        pass

    def end_run(self) -> list[StreamPosition]:
        return []


@dataclass(kw_only=True)
class ReleaseFailure(DataclassException):
    """
    The error a participant fails with when it cannot release what its run holds.
    """

    def error_message(self) -> str:
        return "The run could not be released."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class ParticipantFailingToReleaseItsRun(TickingParticipantOfAnotherProcess):
    """
    Fails when it ends its part in a run.
    """

    def end_run(self) -> list[StreamPosition]:
        raise ReleaseFailure()


@dataclass(kw_only=True)
class ParticipantNotSayingItsRunEnded(TickingParticipantOfAnotherProcess):
    """
    Runs its part of a statechart but never tells the other peers that it ended.
    """

    def _report_outcome(self, *, offer: StatechartRunOffer, **kwargs: Any) -> None:
        pass


@dataclass(kw_only=True)
class ParticipantPublishingBeyondWhatArrives(TickingParticipantOfAnotherProcess):
    """
    Says its run ended after changes that no other peer ever receives.
    """

    def end_run(self) -> list[StreamPosition]:
        super().end_run()
        return [
            StreamPosition(
                origin=MessageOrigin(
                    sender=self.sender,
                    model_id=self.synchronizer.statechart.statechart_id,
                ),
                sequence_number=10**6,
            )
        ]


@dataclass(kw_only=True)
class ParticipantFailingAfterItsStepSucceeded(TickingParticipantOfAnotherProcess):
    """
    Fails its run once the step it ticks succeeded and its state was published.
    """

    step_name: str = "perception step"
    """
    The step that succeeds before the run fails.
    """

    def run(self, *, interruption: RunInterruption) -> None:
        [step] = [
            node for node in self._statechart.nodes if node.name == self.step_name
        ]
        while step.life_cycle_state != LifeCycleValue.SUCCEEDED:
            self.executor.tick()
            self.executor.pacer.sleep()
        raise RunFailure(node_name=step.name)


@dataclass(kw_only=True)
class ParticipantFailingAndPublishingBeyondWhatArrives(
    ParticipantPublishingBeyondWhatArrives
):
    """
    Fails its run right away, after changes that no other peer ever receives.
    """

    def run(self, *, interruption: RunInterruption) -> None:
        raise RunFailure(node_name="perception step")
