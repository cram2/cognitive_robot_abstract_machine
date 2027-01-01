"""
One statechart run by the processes of several frameworks together: the process that
built it offers it, every framework it needs takes part once it compiled its share, and
all start together, see :class:`StatechartRunInitiator` and
:class:`StatechartRunParticipant`.

The copies are kept in step by their synchronizers, see :mod:`cramph.statechart_stream`.
"""

from __future__ import annotations

import json
import math
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import timedelta
from uuid import UUID, uuid4

from typing_extensions import Any, TypeVar

from cramph.data_types import Framework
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
from cramph.context import StatechartContext
from cramph.executor import ExecutorExtension, StatechartExecutor
from cramph.node import ReadingFramework
from cramph.statechart import Statechart
from cramph.statechart_stream import TickedStatechartSynchronizer
from krrood.adapters.exceptions import JSONSerializationError
from krrood.adapters.json_serializer import JSONData, from_json, to_json
from krrood.patterns.interface import Interface
from krrood.utils import get_full_class_name
from krrood_synchronization.messages import Sender, StreamPosition
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.world import World

# %% errors travelling between peers


@dataclass(kw_only=True)
class ErrorReport:
    """
    An error sent to another process, which rebuilds it where it can.
    """

    error_class_name: str
    """
    The fully qualified name of the class of the error.
    """

    message: str
    """
    What the error says.
    """

    serialized_error: str | None = None
    """
    The error serialized as JSON text, rebuilt only where the world it refers to is at
    hand; ``None`` if it could not be serialized.
    """

    @classmethod
    def from_exception(cls, *, error: Exception) -> ErrorReport:
        """
        :return: The report of `error`, without the serialized error if `error` holds
            something that cannot be serialized, such as an expression.
        """
        return cls(
            error_class_name=get_full_class_name(type(error)),
            message=str(error),
            serialized_error=cls._serialize(error=error),
        )

    @staticmethod
    def _serialize(*, error: Exception) -> str | None:
        """
        :return: `error` as JSON text, or ``None`` if it cannot be serialized.
        """
        # A peer that cannot serialize its error still reports its class and message.
        try:
            return json.dumps(to_json(error))
        except JSONSerializationError:
            return None

    def to_exception(
        self, *, statechart_id: UUID, peer: Sender, world: World
    ) -> Exception:
        """
        :param statechart_id: The statechart whose run failed.
        :param peer: The peer whose run failed.
        :param world: The world the error may refer to.
        :return: The error rebuilt, or a :class:`PeerFailedError` naming its class and
            message if it cannot be rebuilt here.
        """
        rebuilt = self.rebuild_error(
            **WorldEntityWithIDKwargsTracker.from_world(world=world).create_kwargs()
        )
        if rebuilt is not None:
            return rebuilt
        return PeerFailedError(
            statechart_id=statechart_id,
            peer=peer,
            error_class_name=self.error_class_name,
            message=self.message,
        )

    def rebuild_error(self, **kwargs: Any) -> Exception | None:
        """
        :param kwargs: Handed to the deserialization of the error, such as the entities
            of the world it refers to.
        :return: The error, or ``None`` if it was not serialized or this process cannot
            import or construct its class.
        """
        if self.serialized_error is None:
            return None
        # The receiver still learns what failed when the error cannot be rebuilt.
        try:
            return from_json(json.loads(self.serialized_error), **kwargs)
        except (JSONSerializationError, TypeError):
            return None


# %% the messages


@dataclass(kw_only=True)
class StatechartRunMessage(ABC):
    """
    A message about running one statechart, sent by one of the peers running it.
    """

    statechart_id: UUID
    """
    The statechart run.
    """

    sender: Sender
    """
    The peer that sent the message.
    """


@dataclass(kw_only=True)
class FrameworkRunOptions:
    """
    How the peer of one framework runs its share of a statechart, such as what it
    produces to debug the run.
    """

    framework: Framework
    """
    The framework whose peer reads :attr:`document`.
    """

    document: str
    """
    The options as JSON text, which only the peer of :attr:`framework` reads, so that a
    peer need not import the classes of another framework to read an offer.
    """


@dataclass(kw_only=True)
class StatechartRunOffer(StatechartRunMessage):
    """
    Asks the peer of every framework a statechart needs to take part in running it.
    """

    statechart_document: str
    """
    The document of the statechart as JSON text, read by a peer only once it holds the
    changes of :attr:`required_positions`, since the statechart may refer to them.
    """

    required_frameworks: list[Framework]
    """
    The frameworks whose peers take part, each ticking the nodes of its framework.
    """

    statechart_position: StreamPosition
    """
    How far :attr:`statechart_document` holds the changes of the offering copy, which
    the copies read from it count as applied.
    """

    required_positions: list[StreamPosition]
    """
    The changes of other models, such as the world, the statechart builds on.
    """

    run_options: list[FrameworkRunOptions] = field(default_factory=list)
    """
    How the peers of the frameworks they name run their share.
    """

    offer_id: UUID = field(default_factory=uuid4)
    """
    Identifies this offer, which its initiator repeats until every peer answered, so a
    peer answers it once and still answers a later offer of the same statechart.
    """

    def run_options_document(self, *, framework: Framework) -> str | None:
        """
        :return: The document of the run options for `framework`, ``None`` if this
            offer gives it none.
        """
        for options in self.run_options:
            if options.framework == framework:
                return options.document
        return None

    def read_statechart(
        self, *, context: StatechartContext, **kwargs: Any
    ) -> Statechart:
        """
        :param context: The context the copy is built in.
        :param kwargs: Handed to :meth:`~cramph.statechart.Statechart.from_json`, such
            as the entities of the world and the framework reading it.
        :return: The copy of the offered statechart.
        """
        return Statechart.from_json(
            data=json.loads(self.statechart_document), context=context, **kwargs
        )


@dataclass(kw_only=True)
class StatechartRunAcceptance(StatechartRunMessage):
    """
    Says that a peer compiled its copy of an offered statechart, follows the updates of
    the other copies, and ticks the nodes of its framework once the run starts.
    """

    framework: Framework
    """
    The framework of the peer.
    """


@dataclass(kw_only=True)
class StatechartRunRefusal(StatechartRunMessage):
    """
    Says that a peer does not take part in running an offered statechart, and why.
    """

    framework: Framework
    """
    The framework of the peer.
    """

    reason: ErrorReport
    """
    The error that kept the peer from taking part.
    """


@dataclass(kw_only=True)
class StatechartRunStart(StatechartRunMessage):
    """
    Tells the peers that took part to start ticking the nodes of their framework.
    """

    participants: list[Sender]
    """
    The peers that take part, one of each framework; a peer that accepted too late is
    not among them and does not run the statechart.
    """


@dataclass(kw_only=True)
class StatechartRunCancellation(StatechartRunMessage):
    """
    Tells every peer that took part to stop running the statechart.
    """


@dataclass(kw_only=True)
class StatechartRunEnd(StatechartRunMessage):
    """
    Says that a peer stopped running a statechart, and how far it published its changes
    by then.
    """

    published_positions: list[StreamPosition]
    """
    The last change the peer published of the statechart and of the other models it
    changes, such as the world.
    """

    error: ErrorReport | None = None
    """
    The error the run of the peer failed with; ``None`` if it ended normally.
    """


StatechartRunMessageType = TypeVar(
    "StatechartRunMessageType", bound=StatechartRunMessage
)

# %% what a peer received of one run


@dataclass(kw_only=True)
class StatechartRunMailbox:
    """
    The messages one peer received about running one statechart, other than offers.

    Thread-safe: messages are put on the thread receiving them and read on the thread
    of the peer.
    """

    statechart_id: UUID
    """
    The statechart run.
    """

    receiver: Sender
    """
    The peer the messages are for.
    """

    _messages: list[StatechartRunMessage] = field(
        default_factory=list, init=False, repr=False
    )
    """
    The messages received, in the order they arrived.
    """

    _condition: threading.Condition = field(
        default_factory=threading.Condition, init=False, repr=False
    )
    """
    Guards :attr:`_messages` and wakes the peer waiting for a message.
    """

    def put(self, *, message: StatechartRunMessage) -> None:
        """
        Keep `message` and wake the peer waiting for one.
        """
        with self._condition:
            self._messages.append(message)
            self._condition.notify_all()

    def received(
        self, *, message_type: type[StatechartRunMessageType]
    ) -> list[StatechartRunMessageType]:
        """
        :return: The messages of `message_type` received so far, in order.
        """
        with self._condition:
            return [
                message
                for message in self._messages
                if isinstance(message, message_type)
            ]

    @property
    def message_count(self) -> int:
        """
        The number of messages received so far, to hand to :meth:`wait_for_message`
        before reading the messages.
        """
        with self._condition:
            return len(self._messages)

    def wait_for_message(self, *, seen_messages: int, timeout: timedelta) -> bool:
        """
        Wait until more than `seen_messages` messages arrived or `timeout` passed, so
        that a message that arrived after the messages were read is not missed.

        :param seen_messages: The :attr:`message_count` from before the messages were
            read.
        :return: Whether more than `seen_messages` messages arrived.
        """
        with self._condition:
            return self._condition.wait_for(
                lambda: len(self._messages) > seen_messages,
                timeout=timeout.total_seconds(),
            )

    @property
    def is_cancelled(self) -> bool:
        """
        Whether the run was cancelled.
        """
        return bool(self.received(message_type=StatechartRunCancellation))

    def ended_peers(self) -> list[Sender]:
        """
        :return: The peers that said their run ended.
        """
        return [end.sender for end in self.received(message_type=StatechartRunEnd)]

    def raise_if_peers_left(self, *, presence: PeerPresence) -> None:
        """
        :raises PeerLeftStatechartError: If peers stopped announcing the statechart
            before they said that their run ended.
        """
        ended_peers = self.ended_peers()
        departed_peers = [
            peer
            for peer in presence.departed_peers(statechart_id=self.statechart_id)
            if peer not in ended_peers
        ]
        if departed_peers:
            raise PeerLeftStatechartError(
                statechart_id=self.statechart_id, peers=departed_peers
            )


# %% the connection between the peers


@dataclass(kw_only=True)
class StatechartRunChannel(ABC):
    """
    A process's connection to the peers it runs statecharts with: it hands each offer to
    the participants of the process whose framework the statechart needs, and every
    other message to the peers of the process following that run.

    Thread-safe: messages arrive on a thread of their own.
    """

    _participants: list[StatechartRunParticipant] = field(
        default_factory=list, init=False, repr=False
    )
    """
    The participants of the process taking offers.
    """

    _mailboxes: list[StatechartRunMailbox] = field(
        default_factory=list, init=False, repr=False
    )
    """
    The mailbox of every run a peer of the process follows.
    """

    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    """
    Guards :attr:`_participants` and :attr:`_mailboxes`.
    """

    @property
    @abstractmethod
    def has_stopped_receiving(self) -> bool:
        """
        Whether no message arrives anymore because handling one of them failed.
        """

    def raise_if_stopped_receiving(self) -> None:
        """
        :raises StatechartRunChannelFailedError: If :attr:`has_stopped_receiving`.
        """
        if self.has_stopped_receiving:
            raise StatechartRunChannelFailedError()

    def send(self, *, message: StatechartRunMessage) -> None:
        """
        Send `message` to every peer.
        """
        self._transmit(content=to_json(message))

    @abstractmethod
    def _transmit(self, *, content: JSONData) -> None:
        """
        Carry a serialized message to the channel of every process, this one included.
        """

    def receive(self, *, content: JSONData) -> None:
        """
        Hand the serialized message `content` to the peers of this process it is for,
        leaving out the peer that sent it.
        """
        message = from_json(content)
        with self._lock:
            participants = list(self._participants)
            mailboxes = list(self._mailboxes)
        if isinstance(message, StatechartRunOffer):
            for participant in participants:
                if (
                    participant.sender != message.sender
                    and participant.framework in message.required_frameworks
                ):
                    participant.receive_offer(offer=message)
            return
        for mailbox in mailboxes:
            if (
                mailbox.statechart_id == message.statechart_id
                and mailbox.receiver != message.sender
            ):
                mailbox.put(message=message)

    def take_offers(self, *, participant: StatechartRunParticipant) -> None:
        """
        Hand `participant` every offer that needs its framework from now on.
        """
        with self._lock:
            self._participants.append(participant)

    def follow_run(
        self, *, statechart_id: UUID, receiver: Sender
    ) -> StatechartRunMailbox:
        """
        :return: The mailbox in which `receiver` gets the messages about running the
            statechart `statechart_id` from now on.
        """
        mailbox = StatechartRunMailbox(statechart_id=statechart_id, receiver=receiver)
        with self._lock:
            self._mailboxes.append(mailbox)
        return mailbox

    def stop_following_run(self, *, mailbox: StatechartRunMailbox) -> None:
        """
        Put no more messages into `mailbox`.
        """
        with self._lock:
            self._mailboxes = [
                followed for followed in self._mailboxes if followed is not mailbox
            ]


# %% telling whether the other peers are still there


class PeerPresence(Interface):
    """
    Announces the statecharts a peer runs and tells which other peers of a statechart
    stopped announcing it.
    """

    @abstractmethod
    def start_announcing(self, *, statechart_id: UUID) -> None:
        """
        Announce from now on that this peer runs the statechart
        `statechart_id`."""

    @abstractmethod
    def stop_announcing(self, *, statechart_id: UUID) -> None:
        """
        Stop announcing the statechart `statechart_id`.
        """

    @abstractmethod
    def departed_peers(self, *, statechart_id: UUID) -> list[Sender]:
        """
        :return: The other peers that announced the statechart `statechart_id` and
            stopped.
        """


@dataclass(kw_only=True)
class RunInterruption(ABC):
    """
    Tells a peer ticking a statechart to stop before the statechart ended.
    """

    @abstractmethod
    def raise_if_interrupted(self) -> None:
        """
        :raises Exception: The reason to stop, if there is one.
        """


@dataclass(kw_only=True)
class StatechartRunInterruption(RunInterruption):
    """
    Stops a peer taking part in a run once its initiator cancelled it, a peer left
    before it said that its run ended, or the peer would no longer learn of either.
    """

    channel: StatechartRunChannel
    """
    Carries the messages of the run to :attr:`mailbox`.
    """

    mailbox: StatechartRunMailbox
    """
    The messages the peer received about the run.
    """

    presence: PeerPresence
    """
    Tells which peers left.
    """

    initiator: Sender
    """
    The peer that offered the statechart.
    """

    def raise_if_interrupted(self) -> None:
        """
        :raises StatechartRunChannelFailedError: If the messages of the peers no longer
            arrive.
        :raises StatechartRunCancelledError: If the initiator cancelled the run.
        :raises PeerLeftStatechartError: If a peer left before it ended its run.
        """
        self.channel.raise_if_stopped_receiving()
        if self.mailbox.is_cancelled:
            raise StatechartRunCancelledError(
                statechart_id=self.mailbox.statechart_id, initiator=self.initiator
            )
        self.mailbox.raise_if_peers_left(presence=self.presence)


# %% offering a statechart and running it with the peers that took part


@dataclass(kw_only=True)
class StatechartRunInitiator:
    """
    Runs the statechart an executor compiled together with one peer of every other
    framework it needs: offers it, starts it once each took part, ticks the nodes of its
    own framework until it ended, and raises the error a peer's run failed with.
    """

    sender: Sender
    """
    The peer this initiator is.
    """

    channel: StatechartRunChannel
    """
    Carries the messages to the other peers.
    """

    presence: PeerPresence
    """
    Announces the run and tells which peers left.
    """

    synchronizer: TickedStatechartSynchronizer
    """
    Keeps the copy of this process in step with the others.
    """

    answer_timeout: timedelta = timedelta(seconds=30)
    """
    How long the peers have to compile their copies and answer an offer.
    """

    end_timeout: timedelta = timedelta(seconds=30)
    """
    How long the peers have to report the end of their run, and their final changes to
    arrive, once the copy of this process ended or the run was cancelled.
    """

    offer_repeat_period: timedelta = timedelta(seconds=1)
    """
    How long to wait for answers before offering the statechart again, so that a peer
    whose connection was not yet discovered when it was first offered still gets it.
    """

    channel_check_period: timedelta = timedelta(seconds=0.1)
    """
    How long to wait for the end of a run before checking again that :attr:`channel`
    still receives messages.
    """

    _mailbox: StatechartRunMailbox | None = field(init=False, default=None)
    """
    The messages received about the current run; ``None`` between runs.
    """

    _participants: list[Sender] = field(init=False, default_factory=list)
    """
    The peers that took part in the current run.
    """

    _has_awaited_final_changes: bool = field(init=False, default=False)
    """
    Whether the current run waited for the final changes of its peers, so that those
    that never arrive are not waited for again.
    """

    _cancel_requested: threading.Event = field(
        init=False, default_factory=threading.Event
    )
    """
    Set by :meth:`cancel` to stop the current run.
    """

    @property
    def statechart(self) -> Statechart:
        """
        The statechart run, which the executor compiled.
        """
        return self.synchronizer.statechart

    def cancel(self) -> None:
        """
        Stop the current run from another thread: :meth:`run` raises
        :class:`~cramph.exceptions.StatechartRunCancelledError` once it notices, and
        every peer is told to stop.
        """
        self._cancel_requested.set()

    def close(self) -> None:
        """
        Release the connections of this initiator to its peers, once it runs no further
        statechart.
        """

    def run(
        self,
        *,
        executor: StatechartExecutor,
        run_options: list[FrameworkRunOptions] | None = None,
    ) -> None:
        """
        Offer the statechart `executor` compiled, start it once every peer it needs took
        part, and tick it until it ended; cancel the run if anything fails meanwhile.

        :param run_options: How the peers of the frameworks they name run their share.
        :raises MissingPeersError: If no peer of a framework the statechart needs took
            part in time.
        :raises SeveralPeersOfOneFrameworkError: If several peers of one framework took
            part.
        :raises PeerLeftStatechartError: If a peer stopped announcing the statechart
            before its run ended.
        :raises StatechartRunCancelledError: If :meth:`cancel` stopped the run.
        :raises StatechartRunChannelFailedError: If the messages of the peers no longer
            arrive.
        :raises Exception: The error a peer refused the offer or failed its run with.
        """
        self._cancel_requested.clear()
        self._has_awaited_final_changes = False
        self._mailbox = self.channel.follow_run(
            statechart_id=self.statechart.statechart_id, receiver=self.sender
        )
        self.presence.start_announcing(statechart_id=self.statechart.statechart_id)
        required_frameworks = self._required_frameworks()
        has_finished = False
        try:
            self._offer(
                required_frameworks=required_frameworks, run_options=run_options or []
            )
            self.channel.send(
                message=StatechartRunStart(
                    statechart_id=self.statechart.statechart_id,
                    sender=self.sender,
                    participants=self._participants,
                )
            )
            while not self.statechart.is_ended():
                self.channel.raise_if_stopped_receiving()
                self._accepting_peers(required_frameworks=required_frameworks)
                self._raise_if_cancel_requested()
                self._raise_if_a_peer_failed()
                self._mailbox.raise_if_peers_left(presence=self.presence)
                executor.tick()
                executor.pacer.sleep()
            self._finish()
            executor.tick()
            has_finished = True
        finally:
            if not has_finished and not self._has_awaited_final_changes:
                self._cancel()
            self.presence.stop_announcing(statechart_id=self.statechart.statechart_id)
            self.channel.stop_following_run(mailbox=self._mailbox)
            self._mailbox = None
            self._participants = []

    def _required_frameworks(self) -> list[Framework]:
        """
        :return: The frameworks other than the one of this process that tick nodes of
            the statechart, in the order of :class:`Framework`.
        """
        frameworks = {node.ticking_framework for node in self.statechart.nodes}
        return [
            framework
            for framework in Framework
            if framework in frameworks
            and framework != self.statechart.context.framework
        ]

    def _offer(
        self,
        *,
        required_frameworks: list[Framework],
        run_options: list[FrameworkRunOptions],
    ) -> None:
        """
        Offer the statechart with `run_options` and wait until the peer of each of
        `required_frameworks` took part.

        :raises MissingPeersError: If no peer of a framework answered in
            time.
        :raises SeveralPeersOfOneFrameworkError: If several peers of one
            framework took part.
        :raises StatechartRunChannelFailedError: If the messages of the peers
            no longer arrive.
        :raises Exception: The error a peer refused the offer with.
        """
        offer = StatechartRunOffer(
            statechart_id=self.statechart.statechart_id,
            sender=self.sender,
            statechart_document=json.dumps(self.statechart.to_json()),
            required_frameworks=required_frameworks,
            statechart_position=self.synchronizer.mark_handed_over(),
            required_positions=self.synchronizer.required_participant_positions,
            run_options=run_options,
        )
        deadline = time.monotonic() + self.answer_timeout.total_seconds()
        offered_at = -math.inf
        while True:
            seen_messages = self._mailbox.message_count
            if (
                time.monotonic() - offered_at
                >= self.offer_repeat_period.total_seconds()
            ):
                self.channel.send(message=offer)
                offered_at = time.monotonic()
            self.channel.raise_if_stopped_receiving()
            self._raise_if_cancel_requested()
            self._raise_if_refused()
            accepting_peers = self._accepting_peers(
                required_frameworks=required_frameworks
            )
            if all(accepting_peers.values()):
                self._participants = [
                    peer for peers in accepting_peers.values() for peer in peers
                ]
                return
            if time.monotonic() >= deadline:
                raise MissingPeersError(
                    statechart_id=self.statechart.statechart_id,
                    frameworks=[
                        framework
                        for framework, peers in accepting_peers.items()
                        if not peers
                    ],
                    timeout=self.answer_timeout,
                )
            self._mailbox.wait_for_message(
                seen_messages=seen_messages,
                timeout=min(
                    timedelta(seconds=deadline - time.monotonic()),
                    self.offer_repeat_period,
                ),
            )

    def _raise_if_cancel_requested(self) -> None:
        """
        :raises StatechartRunCancelledError: If :meth:`cancel` was called during the
            current run.
        """
        if self._cancel_requested.is_set():
            raise StatechartRunCancelledError(
                statechart_id=self.statechart.statechart_id, initiator=self.sender
            )

    def _raise_if_refused(self) -> None:
        """
        :raises Exception: The error the first peer that refused the offer refused it
            with.
        """
        refusals = self._mailbox.received(message_type=StatechartRunRefusal)
        if not refusals:
            return
        raise refusals[0].reason.to_exception(
            statechart_id=self.statechart.statechart_id,
            peer=refusals[0].sender,
            world=self.statechart.context.world,
        )

    def _accepting_peers(
        self, *, required_frameworks: list[Framework]
    ) -> dict[Framework, list[Sender]]:
        """
        :return: The peers that accepted the offer so far, by each framework in
            `required_frameworks`.
        :raises SeveralPeersOfOneFrameworkError: If several peers of one framework
            accepted it.
        """
        accepting_peers = {framework: [] for framework in required_frameworks}
        for acceptance in self._mailbox.received(message_type=StatechartRunAcceptance):
            accepting_peers[acceptance.framework].append(acceptance.sender)
        for framework, peers in accepting_peers.items():
            if len(peers) > 1:
                raise SeveralPeersOfOneFrameworkError(
                    statechart_id=self.statechart.statechart_id,
                    framework=framework,
                    peers=peers,
                )
        return accepting_peers

    def _raise_if_a_peer_failed(self) -> None:
        """
        If the run of a peer failed, cancel the run before raising the error of that
        peer, see :meth:`_cancel`.

        :raises Exception: The error the run of the first peer taking part that failed
            failed with.
        """
        for end in self._mailbox.received(message_type=StatechartRunEnd):
            if end.error is not None and end.sender in self._participants:
                self._cancel()
                raise end.error.to_exception(
                    statechart_id=self.statechart.statechart_id,
                    peer=end.sender,
                    world=self.statechart.context.world,
                )

    def _finish(self) -> None:
        """
        Wait until every peer that took part reported the end of its run and the copy of
        this process holds its final changes.

        :raises StatechartRunEndsMissingError: If a peer reported no end in time.
        :raises StatechartRunChannelFailedError: If the messages of the peers no longer
            arrive.
        :raises Exception: The error the run of a peer failed with.
        :raises RequiredChangesNotReceivedError: If the final changes of the peers did
            not arrive in time.
        """
        deadline = time.monotonic() + self.end_timeout.total_seconds()
        missing_peers = self._wait_for_ends(deadline=deadline)
        if missing_peers:
            self.channel.raise_if_stopped_receiving()
            raise StatechartRunEndsMissingError(
                statechart_id=self.statechart.statechart_id,
                peers=missing_peers,
                timeout=self.end_timeout,
            )
        self._raise_if_a_peer_failed()
        if not self._wait_for_final_changes(deadline=deadline):
            raise RequiredChangesNotReceivedError(
                statechart_id=self.statechart.statechart_id,
                positions=self._final_positions(),
                timeout=self.end_timeout,
            )

    def _wait_for_ends(self, *, deadline: float) -> list[Sender]:
        """
        Wait until every peer that took part reported the end of its run, at most until
        `deadline` and only while the messages of the peers arrive.

        :param deadline: The :func:`time.monotonic` time to stop waiting at.
        :return: The peers that took part and reported no end.
        """
        while True:
            seen_messages = self._mailbox.message_count
            ended_peers = self._mailbox.ended_peers()
            missing_peers = [
                peer for peer in self._participants if peer not in ended_peers
            ]
            remaining_time = timedelta(seconds=deadline - time.monotonic())
            if (
                not missing_peers
                or self.channel.has_stopped_receiving
                or remaining_time <= timedelta(0)
            ):
                return missing_peers
            self._mailbox.wait_for_message(
                seen_messages=seen_messages,
                timeout=min(remaining_time, self.channel_check_period),
            )

    def _final_positions(self) -> list[StreamPosition]:
        """
        :return: The last changes the peers published that reported the end of their
            run.
        """
        return [
            position
            for end in self._mailbox.received(message_type=StatechartRunEnd)
            for position in end.published_positions
        ]

    def _wait_for_final_changes(self, *, deadline: float) -> bool:
        """
        Wait until this process holds the changes at :meth:`_final_positions`, at most
        until `deadline`.

        :param deadline: The :func:`time.monotonic` time to stop waiting at.
        :return: Whether this process holds them.
        """
        has_caught_up = self.synchronizer.wait_until_caught_up(
            positions=self._final_positions(),
            timeout=timedelta(seconds=max(deadline - time.monotonic(), 0)),
        )
        self._has_awaited_final_changes = True
        return has_caught_up

    def _cancel(self) -> None:
        """
        Tell every peer to stop running the statechart, and wait until those that took
        part said they stopped and this process holds their final changes, at most
        :attr:`end_timeout`. Ends and changes that never arrive raise nothing, so that
        they do not hide why the run is cancelled.
        """
        self.channel.send(
            message=StatechartRunCancellation(
                statechart_id=self.statechart.statechart_id, sender=self.sender
            )
        )
        deadline = time.monotonic() + self.end_timeout.total_seconds()
        self._wait_for_ends(deadline=deadline)
        self._wait_for_final_changes(deadline=deadline)


# %% an executor running its statecharts with its peers


@dataclass(kw_only=True)
class InitiatingStatechartExecutor(StatechartExecutor):
    """
    Runs every statechart it compiled with the peers of the other frameworks the
    statechart needs, ticking the nodes of the framework of its context, see
    :class:`StatechartRunInitiator`.
    """

    initiator: StatechartRunInitiator | None = None
    """
    Offers the statecharts to the peers and runs them together; ``None`` while this
    executor is not connected to any.
    """

    run_options: list[FrameworkRunOptions] = field(default_factory=list)
    """
    How the peers of the frameworks they name run their share of the next statechart.
    """

    def default_executor_extensions(self) -> list[ExecutorExtension]:
        """
        :return: The synchronizer of :attr:`initiator`, if there is one, which keeps the
            statechart in step with the copies of the peers.
        """
        if self.initiator is None:
            return []
        return [self.initiator.synchronizer]

    def compile(self, *, statechart: Statechart, starts_nodes: bool = False) -> None:
        """
        Differs from :meth:`~cramph.executor.StatechartExecutor.compile` in starting no
        node by default: they start once every peer took part in the run.
        """
        super().compile(statechart=statechart, starts_nodes=starts_nodes)

    def execute(self) -> None:
        """
        Runs the compiled statechart with the peers, see :meth:`run_with_peers`.
        """
        self.run_with_peers()

    def run_with_peers(self) -> None:
        """
        Run the compiled statechart with the peers until it ended, see
        :meth:`StatechartRunInitiator.run`, then tell every extension that the run
        stopped.

        :raises MissingRunInitiatorError: If there is no :attr:`initiator`.
        """
        if self.initiator is None:
            raise MissingRunInitiatorError()
        try:
            self.initiator.run(executor=self, run_options=self.run_options)
        finally:
            self.finish_run()

    def close(self) -> None:
        """
        Also releases the connections of :attr:`initiator` to the peers, see
        :meth:`~cramph.executor.Executor.close`.
        """
        if self.initiator is None:
            return
        self.initiator.close()


# %% taking part in running a statechart another peer offered


@dataclass(kw_only=True)
class OfferedRun:
    """
    A run another peer offered, and what a participant received about it since.
    """

    offer: StatechartRunOffer
    """
    The offer.
    """

    mailbox: StatechartRunMailbox
    """
    The messages about the run received since the offer arrived.
    """


@dataclass(kw_only=True)
class StatechartRunParticipant(ABC):
    """
    Takes part in running the statecharts other peers offer, ticking the nodes of its
    framework: prepares its copy, answers the offer, waits for the start, runs its copy
    and reports how its run ended.
    """

    sender: Sender
    """
    The peer this participant is.
    """

    framework: Framework
    """
    The framework whose nodes this participant ticks.
    """

    channel: StatechartRunChannel
    """
    Carries the messages to the other peers.
    """

    presence: PeerPresence
    """
    Announces the runs this participant takes part in and tells which peers left.
    """

    start_timeout: timedelta = timedelta(seconds=60)
    """
    How long to wait for the start of a run after accepting it.
    """

    presence_poll_interval: timedelta = timedelta(seconds=0.1)
    """
    How often a participant waiting for the start looks whether a peer left.
    """

    _offered_runs: list[OfferedRun] = field(
        default_factory=list, init=False, repr=False
    )
    """
    The runs offered and not taken yet, oldest first.
    """

    _offer_condition: threading.Condition = field(
        default_factory=threading.Condition, init=False, repr=False
    )
    """
    Guards :attr:`_offered_runs` and :attr:`_running_statechart_id`, and wakes the
    thread waiting for an offer.
    """

    _running_statechart_id: UUID | None = field(init=False, default=None)
    """
    The statechart this participant takes part in running; ``None`` while it runs none.
    """

    _answered_offer_ids: set[UUID] = field(default_factory=set, init=False, repr=False)
    """
    The offers this participant answered, so that an offer its initiator repeats is
    answered only once.
    """

    def __post_init__(self) -> None:
        """
        Take the offers that need the framework of this participant from now on.
        """
        self.channel.take_offers(participant=self)

    @property
    def is_busy(self) -> bool:
        """
        Whether this participant runs a statechart or has an offer waiting.
        """
        return self._running_statechart_id is not None or bool(self._offered_runs)

    def receive_offer(self, *, offer: StatechartRunOffer) -> None:
        """
        Keep `offer` until it is taken, following its run from now on so that nothing
        sent about it meanwhile is lost, or refuse it if this participant is busy.

        An offer answered before is ignored.
        """
        with self._offer_condition:
            if offer.offer_id in self._answered_offer_ids:
                return
            self._answered_offer_ids.add(offer.offer_id)
            is_busy = self.is_busy
            if not is_busy:
                self._offered_runs.append(
                    OfferedRun(
                        offer=offer,
                        mailbox=self.channel.follow_run(
                            statechart_id=offer.statechart_id, receiver=self.sender
                        ),
                    )
                )
                self._offer_condition.notify_all()
        if not is_busy:
            return
        self._send_refusal(
            offer=offer,
            error=ParticipantBusyError(
                statechart_id=offer.statechart_id, framework=self.framework
            ),
        )

    def take_next_offered_run(self, *, timeout: timedelta) -> OfferedRun | None:
        """
        :return: The run offered longest ago and not taken yet, which this participant
            counts as running from now on, waiting at most `timeout` for one; ``None``
            if none was offered.
        :raises StatechartRunChannelFailedError: If no offer can arrive anymore.
        """
        self.channel.raise_if_stopped_receiving()
        with self._offer_condition:
            self._offer_condition.wait_for(
                lambda: bool(self._offered_runs), timeout=timeout.total_seconds()
            )
            if not self._offered_runs:
                return None
            offered_run = self._offered_runs.pop(0)
            self._running_statechart_id = offered_run.offer.statechart_id
            return offered_run

    def serve(self, *, stopped: threading.Event, poll_interval: timedelta) -> None:
        """
        Take part in every offered run until `stopped` is set.

        :param poll_interval: How long to wait for an offer before looking at `stopped`
            again.
        """
        while not stopped.is_set():
            offered_run = self.take_next_offered_run(timeout=poll_interval)
            if offered_run is not None:
                self.take_part(offered_run=offered_run)

    def take_part(self, *, offered_run: OfferedRun) -> None:
        """
        Prepare the copy of the statechart of `offered_run`, accept the offer, run the
        copy once the run starts, and report how the run ended; refuse the offer if the
        copy cannot be prepared.
        """
        offer = offered_run.offer
        mailbox = offered_run.mailbox
        self.presence.start_announcing(statechart_id=offer.statechart_id)
        has_accepted = False
        error = None
        published_positions = []
        # The one place a peer catches an error: the other peers learn it and stop.
        try:
            try:
                self.prepare(offer=offer)
                self.channel.send(
                    message=StatechartRunAcceptance(
                        statechart_id=offer.statechart_id,
                        sender=self.sender,
                        framework=self.framework,
                    )
                )
                has_accepted = True
                interruption = StatechartRunInterruption(
                    mailbox=mailbox,
                    presence=self.presence,
                    channel=self.channel,
                    initiator=offer.sender,
                )
                start = self._wait_for_start(mailbox=mailbox, interruption=interruption)
                if self.sender in start.participants:
                    self.run(interruption=interruption)
            finally:
                published_positions = self.end_run()
        except Exception as raised:
            error = raised
        finally:
            try:
                self._report_outcome(
                    offer=offer,
                    has_accepted=has_accepted,
                    error=error,
                    published_positions=published_positions,
                )
            finally:
                self._leave_run(offer=offer, mailbox=mailbox)

    def _report_outcome(
        self,
        *,
        offer: StatechartRunOffer,
        has_accepted: bool,
        error: Exception | None,
        published_positions: list[StreamPosition],
    ) -> None:
        """
        Tell the peers how this participant's part in the run of `offer`
        ended: refuse it if the copy was not prepared, otherwise say that the
        run ended.

        :param error: What stopped this participant, None if nothing
            did.
        :param published_positions: The last changes this participant
            published.
        """
        if not has_accepted:
            self._send_refusal(offer=offer, error=error)
            return
        self.channel.send(
            message=StatechartRunEnd(
                statechart_id=offer.statechart_id,
                sender=self.sender,
                published_positions=published_positions,
                error=None
                if error is None
                else ErrorReport.from_exception(error=error),
            )
        )

    def _leave_run(
        self, *, offer: StatechartRunOffer, mailbox: StatechartRunMailbox
    ) -> None:
        """
        Stop announcing the statechart of `offer` and listening to its run, and take
        offers again, even if stopping one of them raises.
        """
        try:
            self.presence.stop_announcing(statechart_id=offer.statechart_id)
            self.channel.stop_following_run(mailbox=mailbox)
        finally:
            with self._offer_condition:
                self._running_statechart_id = None

    def _send_refusal(self, *, offer: StatechartRunOffer, error: Exception) -> None:
        """
        Refuse `offer` because of `error`.
        """
        self.channel.send(
            message=StatechartRunRefusal(
                statechart_id=offer.statechart_id,
                sender=self.sender,
                framework=self.framework,
                reason=ErrorReport.from_exception(error=error),
            )
        )

    def _wait_for_start(
        self, *, mailbox: StatechartRunMailbox, interruption: RunInterruption
    ) -> StatechartRunStart:
        """
        Wait until the run of the statechart of `mailbox` starts.

        :return: The start of the run.
        :raises StatechartRunNotStartedError: If it neither starts nor is interrupted
            within :attr:`start_timeout`.
        """
        deadline = time.monotonic() + self.start_timeout.total_seconds()
        while True:
            seen_messages = mailbox.message_count
            if starts := mailbox.received(message_type=StatechartRunStart):
                return starts[0]
            interruption.raise_if_interrupted()
            if time.monotonic() >= deadline:
                raise StatechartRunNotStartedError(
                    statechart_id=mailbox.statechart_id, timeout=self.start_timeout
                )
            mailbox.wait_for_message(
                seen_messages=seen_messages,
                timeout=min(
                    timedelta(seconds=deadline - time.monotonic()),
                    self.presence_poll_interval,
                ),
            )

    @abstractmethod
    def prepare(self, *, offer: StatechartRunOffer) -> None:
        """
        Read the statechart of `offer` as the framework of this participant, once its
        process holds the changes it requires, and compile it, following the updates of
        the other copies.
        """

    @abstractmethod
    def run(self, *, interruption: RunInterruption) -> None:
        """
        Tick the nodes of the framework of this participant until the copy ended.

        :raises Exception: What `interruption` raises, checked before every tick.
        """

    @abstractmethod
    def end_run(self) -> list[StreamPosition]:
        """
        Release what the run of the copy holds, whether it was prepared or not.

        :return: The last change this participant published of the statechart and of the
            other models it changes; none if it published nothing.
        """


@dataclass(kw_only=True)
class TickingParticipant(StatechartRunParticipant):
    """
    Takes part in running statecharts by ticking its copy with an executor whose
    extensions include :attr:`synchronizer`, as a framework without a control loop of
    its own does.
    """

    executor: StatechartExecutor
    """
    Compiles and ticks the copy, in a context naming :attr:`framework`.
    """

    synchronizer: TickedStatechartSynchronizer
    """
    Keeps the copy in step with the others, as an extension of :attr:`executor`.
    """

    required_changes_timeout: timedelta = timedelta(seconds=30)
    """
    How long to wait for the changes an offered statechart builds on.
    """

    _statechart: Statechart | None = field(init=False, default=None)
    """
    The copy of the current run; ``None`` until it compiled.
    """

    def prepare(self, *, offer: StatechartRunOffer) -> None:
        """
        :raises RequiredChangesNotReceivedError: If the changes the statechart builds on
            do not arrive within :attr:`required_changes_timeout`.
        """
        if not self.synchronizer.wait_until_caught_up(
            positions=offer.required_positions, timeout=self.required_changes_timeout
        ):
            raise RequiredChangesNotReceivedError(
                statechart_id=offer.statechart_id,
                positions=offer.required_positions,
                timeout=self.required_changes_timeout,
            )
        statechart = offer.read_statechart(
            context=self.executor.context, **self._reading_kwargs()
        )
        self.executor.compile(statechart=statechart, starts_nodes=False)
        self.synchronizer.record_applied(position=offer.statechart_position)
        self._statechart = statechart

    def _reading_kwargs(self) -> dict[str, Any]:
        """
        :return: The keyword arguments the statechart of an offer is read with: the
            entities of the world, and reading as :attr:`framework`.
        """
        return {
            **WorldEntityWithIDKwargsTracker.from_world(
                world=self.executor.context.world
            ).create_kwargs(),
            **ReadingFramework(reader=self.framework).create_kwargs(),
        }

    def run(self, *, interruption: RunInterruption) -> None:
        while not self._statechart.is_ended():
            interruption.raise_if_interrupted()
            self.executor.tick()
            self.executor.pacer.sleep()

    def end_run(self) -> list[StreamPosition]:
        if self._statechart is None:
            return []
        self.executor.finish_run()
        self._statechart = None
        return [
            participant.latest_published_position
            for participant in (
                self.synchronizer,
                *self.synchronizer.required_participants,
            )
            if participant.published_sequence_number > 0
        ]
