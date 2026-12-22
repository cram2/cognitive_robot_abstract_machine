"""
Copies of a statechart in several processes kept in step: each copy publishes the
changes it made as a stream of updates and applies those of the other copies, through a
:class:`StatechartSynchronizer`, a :class:`TickedStatechartSynchronizer` for the copy an
executor ticks, or a :class:`StatechartObserver` that joins from a snapshot.
"""

from __future__ import annotations

import queue
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from uuid import UUID

from typing_extensions import Any, Iterator

from cramph.context import StatechartContext
from cramph.data_types import Framework
from cramph.exceptions import NoStatechartSynchronizedError
from cramph.executor import Executor, StatechartExecutor, TickingExecutorExtension
from cramph.node import DeserializedNodeTracker, ReadingFramework
from cramph.reported_statechart import ReportedNodeStates
from cramph.statechart import Statechart
from cramph.statechart_changes import StatechartChangeBlock
from krrood.adapters.json_serializer import JSONData, from_json, to_json
from krrood_synchronization.messages import (
    Message,
    MessageOrigin,
    ReceivedMessage,
    Sender,
    StreamPosition,
)
from krrood_synchronization.stream_participants import (
    HeldBackMessages,
    ReceivingParticipant,
    StreamParticipant,
)
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.world import World

# %% the updates


@dataclass(kw_only=True)
class StatechartUpdate(Message):
    """
    A change of a statechart: a block of changes to its structure, the states of its
    nodes, or both, in which case the states may name the nodes the block adds.
    """

    change_block: StatechartChangeBlock | None = None
    """
    A block of changes the statechart made, whole: every receiver builds the nodes its
    framework ticks and a stand-in for every other, see
    :class:`~cramph.node.ReadingFramework`.
    """

    node_states: ReportedNodeStates | None = None
    """
    The states of the nodes of the statechart after :attr:`change_block`.
    """

    def apply(
        self, *, statechart: Statechart, ticking_framework: Framework | None
    ) -> None:
        """
        Apply :attr:`change_block` to `statechart`, then :attr:`node_states`.

        :param ticking_framework: The framework ticking `statechart`, whose nodes keep
            their states, see :meth:`~cramph.reported_statechart.ReportedNodeStates.apply`.
        :raises ReportedNodeNotInStatechartError: If :attr:`node_states` names a node
            `statechart` does not hold.
        """
        if self.change_block is not None:
            self.change_block.apply(statechart=statechart)
        if self.node_states is not None:
            self.node_states.apply(
                statechart=statechart, ticking_framework=ticking_framework
            )


@dataclass(kw_only=True)
class StatechartSnapshot:
    """
    A running statechart as a process joining it starts from: the statechart, the states
    of its nodes, and how far they contain the stream of every copy.
    """

    statechart: Statechart
    """
    The statechart, whose document holds its structure and no states.
    """

    node_states: ReportedNodeStates
    """
    The states of every node of :attr:`statechart`.
    """

    contained_positions: list[StreamPosition]
    """
    The position of the last update of each copy of :attr:`statechart` it contains.
    """


# %% the synchronizer


@dataclass(kw_only=True)
class StatechartSynchronizer(ReceivingParticipant):
    """
    Keeps a copy of a statechart that no executor of its process ticks in step with its
    other copies: applies their updates, each once and as soon as the process caught up
    with what it requires. Such a copy changes nothing, so it publishes nothing; the
    copies that tick publish, see :class:`TickedStatechartSynchronizer`.
    """

    sender: Sender
    """
    The node of the process the copy is in.
    """

    required_participants: list[StreamParticipant] = field(default_factory=list)
    """
    The participants of the other streams of the process, such as the synchronizer of
    its world.

    An update requires what they contain, since a block may refer to what they changed.
    """

    statechart: Statechart | None = field(init=False, default=None)
    """
    The copy kept in step, see :meth:`start_synchronizing`.
    """

    update_poll_interval: timedelta = timedelta(seconds=0.01)
    """
    The time between two looks at whether the copy caught up, see
    :meth:`wait_until_caught_up`.
    """

    _held_back_messages: HeldBackMessages = field(init=False, repr=False)
    """
    The updates received and not applied yet.
    """

    _application_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    """
    Keeps updates released on different threads from being applied out of order.
    """

    def __post_init__(self) -> None:
        """
        Holds nothing back yet, see :meth:`_drop_held_back_messages`.
        """
        self._drop_held_back_messages()

    def _drop_held_back_messages(self) -> None:
        """
        Hold the updates received from now on back until this copy and the
        :attr:`required_participants` caught up with what they require, and drop those
        held back so far.
        """
        self._held_back_messages = HeldBackMessages(
            participants=[self, *self.required_participants],
            waits_for_unkept_models=self.waits_for_unkept_models,
        )

    @property
    def waits_for_unkept_models(self) -> bool:
        """
        :return: Whether an update waits for the positions it requires of models the
            process keeps no copy of, see
            :attr:`~krrood_synchronization.stream_participants.HeldBackMessages.waits_for_unkept_models`.
        """
        return True

    def start_synchronizing(self, *, statechart: Statechart) -> None:
        """
        Keep `statechart` in step from now on, after the blocks it holds now, which are
        left to the document it was handed over in, and mark it as shared.

        It drops the updates held back and the divergences of the previous statechart.
        """
        statechart.is_shared = True
        with self._application_lock:
            self.statechart = statechart
            self._drop_held_back_messages()
            self.forget_divergences()

    @property
    def origin(self) -> MessageOrigin:
        """
        :raises NoStatechartSynchronizedError: If no statechart is kept in step yet.
        """
        if self.statechart is None:
            raise NoStatechartSynchronizedError()
        return MessageOrigin(sender=self.sender, model_id=self.statechart.statechart_id)

    # %% applying the updates of the other copies

    def receive(self, *, received: ReceivedMessage) -> None:
        self._hold_back(received=received)
        self.apply_ready_messages()

    def _hold_back(self, *, received: ReceivedMessage) -> None:
        """
        Hold `received` back until the process caught up with what it requires, if it is
        an update of :attr:`statechart`.
        """
        with self._application_lock:
            if (
                self.statechart is None
                or received.position.origin.model_id != self.statechart.statechart_id
            ):
                return
            self._held_back_messages.hold(received=received)

    @contextmanager
    def holding_updates_back(self) -> Iterator[None]:
        """
        Apply no update to the copy within this block, so that the copy can be changed
        meanwhile; an update received meanwhile is applied once the block ends.
        """
        with self._application_lock:
            yield

    def wait_until_caught_up(
        self, *, positions: list[StreamPosition], timeout: timedelta
    ) -> bool:
        """
        Wait until this copy and the :attr:`required_participants` contain the changes
        published at `positions` and those before them, applying the updates held back
        as the process catches up with what they require. A position of a model the
        process keeps no copy of is not waited for.

        :return: Whether they contained them before `timeout` passed and while no update
            of a publisher of `positions` failed to apply.
        """
        catching_up = HeldBackMessages(
            participants=self._participants_kept_in_step(),
            waits_for_unkept_models=False,
        )
        deadline = time.monotonic() + timeout.total_seconds()
        while True:
            if self.statechart is not None:
                self.apply_ready_messages()
            if catching_up.has_caught_up_with_all(positions=positions):
                return True
            if (
                any(
                    self.divergence_from(publisher=position.origin) is not None
                    for position in positions
                )
                or time.monotonic() >= deadline
            ):
                return False
            time.sleep(self.update_poll_interval.total_seconds())

    def _participants_kept_in_step(self) -> list[StreamParticipant]:
        """
        :return: The :attr:`required_participants`, and this synchronizer once it keeps
            a statechart in step.
        """
        if self.statechart is None:
            return list(self.required_participants)
        return [self, *self.required_participants]

    @property
    def required_participant_positions(self) -> list[StreamPosition]:
        """
        What the :attr:`required_participants` contain now, which a change of the copy
        made now builds on.
        """
        return [
            position
            for participant in self.required_participants
            for position in participant.contained_positions
        ]

    def apply_ready_messages(self) -> None:
        """
        Apply the updates held back whose required positions the process caught up with,
        in the order they arrived, leaving out those this copy already contains.

        An update that cannot be applied, such as one reporting the states of a node the
        copy does not hold, is recorded as a divergence from its publisher, see
        :meth:`apply_or_record_divergence`, and the updates behind it are still applied.
        """
        with self._application_lock:
            while (
                received := self._held_back_messages.release_next_ready_message()
            ) is not None:
                if self.has_caught_up_with(position=received.position):
                    continue
                self.apply_or_record_divergence(
                    received=received, apply=self._apply_update
                )

    @property
    def ticking_framework(self) -> Framework | None:
        """
        :return: The framework ticking the copy, whose nodes keep their states when an
            update reports them; None, since no executor ticks this copy, so the updates
            write the state of every node they report.
        """
        return None

    def _reading_kwargs(self) -> dict[str, Any]:
        """
        :return: The keyword arguments with which the framework of the copy's context
            reads an update, building the nodes it ticks and a stand-in for every other,
            see :class:`~cramph.node.ReadingFramework`; none if the context names no
            framework, which builds every node.
        """
        framework = self.statechart.context.framework
        if framework is None:
            return {}
        return ReadingFramework(reader=framework).create_kwargs()

    def _apply_update(self, *, received: ReceivedMessage) -> None:
        """
        Apply `received` to the copy and record it as applied.

        :raises DataclassException: If the update cannot be applied to the copy.
        """
        update = from_json(
            received.content,
            **WorldEntityWithIDKwargsTracker.from_world(
                world=self.statechart.context.world
            ).create_kwargs(),
            **DeserializedNodeTracker.from_statechart(
                statechart=self.statechart
            ).create_kwargs(),
            **self._reading_kwargs(),
        )
        update.apply(
            statechart=self.statechart, ticking_framework=self.ticking_framework
        )
        self.record_applied(position=received.position)


# %% the copy an executor ticks


@dataclass(kw_only=True)
class TickedStatechartSynchronizer(
    StatechartSynchronizer, TickingExecutorExtension, ABC
):
    """
    Keeps the copy of a statechart that its executor ticks in step, as an extension of
    that executor: applies the updates of the other copies before the next tick, so a
    tick never sees the structure change under it, and publishes the states of the
    nodes with the blocks whenever the copy compiled, ticked or stopped.
    """

    published_node_states: ReportedNodeStates | None = field(init=False, default=None)
    """
    The states of the nodes of :attr:`statechart` published last; ``None`` until the
    first are published.
    """

    node_states_repeat_period: timedelta = timedelta(seconds=0.5)
    """
    How long unchanged states of the nodes go without being published again, so that a
    copy missing an update lost on the way catches up with them.
    """

    _node_states_published_at: float = field(init=False, default=0.0)
    """
    The :func:`time.monotonic` time :attr:`published_node_states` were published at.
    """

    published_change_block_count: int = field(init=False, default=0)
    """
    How many blocks of :attr:`statechart` were published or left to its document.
    """

    _sequence_numbers_of_earlier_statecharts: dict[UUID, int] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    How far this synchronizer published the stream of each statechart it kept in step
    before, by statechart id.
    """

    _snapshot_requests: queue.SimpleQueue[Future[JSONData]] = field(
        default_factory=queue.SimpleQueue, init=False, repr=False
    )
    """
    The snapshots requested and not taken yet, see :meth:`request_snapshot`.
    """

    def start_synchronizing(self, *, statechart: Statechart) -> None:
        """
        Also continues the stream of the id of `statechart` where an earlier run left
        it, and publishes the states of `statechart` anew, see
        :meth:`StatechartSynchronizer.start_synchronizing`.
        """
        with self._publication_lock:
            if self.statechart is not None:
                self._sequence_numbers_of_earlier_statecharts[
                    self.statechart.statechart_id
                ] = self.published_sequence_number
            super().start_synchronizing(statechart=statechart)
            self.published_sequence_number = (
                self._sequence_numbers_of_earlier_statecharts.get(
                    statechart.statechart_id, 0
                )
            )
            self.published_change_block_count = len(
                statechart.structure_change_recorder.change_blocks
            )
            self.published_node_states = None

    # %% publishing

    @abstractmethod
    def publish(self, *, message: Message) -> None:
        """
        Number `message` as the next message of this stream and send it to the
        synchronizer of every other copy.
        """
        raise NotImplementedError

    def _take_unpublished_block_updates(self) -> list[StatechartUpdate]:
        """
        :return: One update per block :attr:`statechart` made, rather than received,
            since the last call, without node states, each requiring what this copy
            applied of the other copies and what the :attr:`required_participants`
            contain now.
        """
        change_blocks = self.statechart.structure_change_recorder.change_blocks
        made_blocks = [
            block
            for block in change_blocks[self.published_change_block_count :]
            if not block.was_received
        ]
        self.published_change_block_count = len(change_blocks)
        required_positions = self._required_positions()
        return [
            StatechartUpdate(
                position=StreamPosition(origin=self.origin),
                required_positions=required_positions,
                change_block=block,
            )
            for block in made_blocks
        ]

    def _required_positions(self) -> list[StreamPosition]:
        """
        :return: What this copy applied of the other copies of :attr:`statechart` and
            what the :attr:`required_participants` contain now.
        """
        return [
            *(
                position
                for position in self.applied_positions
                if position.origin.model_id == self.statechart.statechart_id
            ),
            *self.required_participant_positions,
        ]

    # %% handing over and ticking

    def mark_handed_over(self) -> StreamPosition:
        """
        Mark :attr:`statechart` as handed over in a document made now.

        The document holds no node states, so the next update publishes all of them
        anew.

        :return: The position up to which the document holds the changes of this copy,
            for the copy read from it to record as applied.
        """
        with self._publication_lock:
            self.published_node_states = None
            return self.latest_published_position

    def request_snapshot(self) -> Future[JSONData]:
        """
        :return: The serialized :class:`StatechartSnapshot` of :attr:`statechart` taken
            when this copy publishes next, between two of its ticks, see
            :meth:`publish_changes`.

        .. warning:: Taking the snapshot lengthens the tick it follows.
        """
        request = Future()
        self._snapshot_requests.put(request)
        return request

    def _take_requested_snapshots(self, *, tick_count: int) -> None:
        """
        Answer every snapshot request made so far and not cancelled with a snapshot of
        :attr:`statechart`, which contains exactly what this copy published and applied.

        :param tick_count: The tick the states are taken at.
        """
        if self._snapshot_requests.empty():
            return
        with self._publication_lock, self._application_lock:
            snapshot = to_json(
                StatechartSnapshot(
                    statechart=self.statechart,
                    node_states=ReportedNodeStates.from_statechart(
                        statechart=self.statechart,
                        tick_count=tick_count,
                        position=StreamPosition(origin=self.origin),
                        ticking_framework=None,
                    ),
                    contained_positions=[
                        position
                        for position in self.contained_positions
                        if position.origin.model_id == self.statechart.statechart_id
                    ],
                )
            )
        while not self._snapshot_requests.empty():
            request = self._snapshot_requests.get()
            if request.set_running_or_notify_cancel():
                request.set_result(snapshot)

    def receive(self, *, received: ReceivedMessage) -> None:
        """
        Holds `received` back until the next tick, see :meth:`before_tick`, rather than
        applying it on arrival as :meth:`StatechartSynchronizer.receive` does.
        """
        self._hold_back(received=received)

    @property
    def ticking_framework(self) -> Framework | None:
        """
        Differs from :attr:`StatechartSynchronizer.ticking_framework` in being the
        framework of the context of the copy, which ticks its nodes; a context naming no
        framework ticks every node, yet the updates still write every node they report.
        """
        return self.statechart.context.framework

    def publish_changes(self, *, tick_count: int) -> None:
        """
        Publish the :meth:`take_unpublished_updates`, in order, then take the snapshots
        requested, see :meth:`request_snapshot`.

        :param tick_count: The tick the states are taken at.
        """
        for update in self.take_unpublished_updates(tick_count=tick_count):
            self.publish(message=update)
        self._take_requested_snapshots(tick_count=tick_count)

    def take_unpublished_updates(self, *, tick_count: int) -> list[StatechartUpdate]:
        """
        :param tick_count: The tick the states are taken at.
        :return: The :meth:`_take_unpublished_block_updates`, the last of them also
            carrying the states, or a single update with the states if only they
            changed or :attr:`node_states_repeat_period` passed since they were
            published.
        """
        updates = self._take_unpublished_block_updates()
        node_states = ReportedNodeStates.from_statechart(
            statechart=self.statechart,
            tick_count=tick_count,
            position=StreamPosition(origin=self.origin),
            ticking_framework=self.ticking_framework,
        )
        now = time.monotonic()
        if (
            not updates
            and self.published_node_states is not None
            and node_states.reports_same_states_as(other=self.published_node_states)
            and now - self._node_states_published_at
            < self.node_states_repeat_period.total_seconds()
        ):
            return []
        self.published_node_states = node_states
        self._node_states_published_at = now
        updates = updates or [
            StatechartUpdate(
                position=StreamPosition(origin=self.origin),
                required_positions=self._required_positions(),
            )
        ]
        updates[-1].node_states = node_states
        return updates

    def before_compile(self, *, executor: Executor) -> None:
        """
        Keeps the statechart the executor compiles in step, see
        :meth:`start_synchronizing`, unless it is kept in step already.
        """
        if executor.statechart is not self.statechart:
            self.start_synchronizing(statechart=executor.statechart)

    def before_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Applies the updates of the other copies received since the last tick, see
        :meth:`apply_ready_messages`.
        """
        self.apply_ready_messages()

    def after_compile(self, *, executor: StatechartExecutor) -> None:
        """
        Publishes the blocks the compile made, such as those of expanded nodes, and the
        states.
        """
        self.publish_changes(tick_count=executor.tick_count)

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        """
        Publishes what the tick changed.
        """
        self.publish_changes(tick_count=executor.tick_count)

    def after_run(self, *, executor: StatechartExecutor) -> None:
        """
        Publishes what the last tick of the run changed.
        """
        self.publish_changes(tick_count=executor.tick_count)


# %% the copy of a process that only observes


@dataclass(kw_only=True)
class StatechartObserver(StatechartSynchronizer):
    """
    Keeps a copy of a running statechart that holds only its structure and the states of
    its nodes in step, as an inspector does: it reads every node a framework ticks as a
    stand-in and keeps none of the models the statechart builds on, such as its world.
    """

    def start_observing(self, *, snapshot: JSONData) -> None:
        """
        Keep the statechart of the serialized :class:`StatechartSnapshot` `snapshot` in
        step from now on, applying only the updates it does not contain.
        """
        read_snapshot: StatechartSnapshot = from_json(
            snapshot,
            context=StatechartContext(world=World()),
            **self._reading_kwargs(),
        )
        read_snapshot.node_states.apply(
            statechart=read_snapshot.statechart, ticking_framework=None
        )
        for position in read_snapshot.contained_positions:
            self.record_applied(position=position)
        self.start_synchronizing(statechart=read_snapshot.statechart)

    @property
    def waits_for_unkept_models(self) -> bool:
        """
        False, unlike :attr:`StatechartSynchronizer.waits_for_unkept_models`, since this
        copy keeps none of the models the statechart builds on.
        """
        return False

    def _reading_kwargs(self) -> dict[str, Any]:
        """
        Reads a stand-in for every node a framework ticks, unlike
        :meth:`StatechartSynchronizer._reading_kwargs`.
        """
        return ReadingFramework(reader=None).create_kwargs()
