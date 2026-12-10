"""
Copies of a statechart in several processes kept in step: each copy publishes the
changes it made as a stream of updates and applies the updates of the other copies.

What carries the updates between processes is left to a subclass of
:class:`StatechartSynchronizer`, which hands them to the synchronizer of every other
copy.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from uuid import UUID

from cramph.exceptions import NoStatechartSynchronizedError
from cramph.executor import Executor, StatechartExecutor, TickingExecutorExtension
from cramph.node import DeserializedNodeTracker
from cramph.reported_statechart import ReportedNodeStates
from cramph.statechart import Statechart
from cramph.statechart_changes import StatechartChangeBlock
from krrood.adapters.json_serializer import from_json
from krrood_synchronization.messages import (
    Message,
    MessageOrigin,
    ReceivedMessage,
    Sender,
    StreamPosition,
)
from krrood_synchronization.stream_participants import (
    HeldBackMessages,
    StreamParticipant,
)
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)

# %% the updates


@dataclass(kw_only=True)
class StatechartUpdate(Message):
    """
    A change of a statechart: a block of changes to its structure, the states of its
    nodes, or both, in which case the states may name the nodes the block adds.
    """

    change_block: StatechartChangeBlock | None = None
    """
    The structure copy of a block of changes the statechart made, see
    :meth:`~cramph.statechart_changes.StatechartChangeBlock.create_structure_copy`.
    """

    node_states: ReportedNodeStates | None = None
    """
    The states of the nodes of the statechart after :attr:`change_block`.
    """

    def apply(self, *, statechart: Statechart) -> None:
        """
        Apply :attr:`change_block` to `statechart`, then :attr:`node_states`.

        :raises ReportedNodeNotInStatechartError: If :attr:`node_states` names a node
            `statechart` does not hold.
        """
        if self.change_block is not None:
            self.change_block.apply(statechart=statechart)
        if self.node_states is not None:
            self.node_states.apply(statechart=statechart)


# %% the synchronizer


@dataclass(kw_only=True)
class StatechartSynchronizer(StreamParticipant, TickingExecutorExtension, ABC):
    """
    Keeps one copy of a statechart in step with the other copies: publishes what the
    copy changed once compiled, after every tick and when a run stops, and applies each
    update of the other copies once the process caught up with what it requires.

    .. warning:: Updates are applied as they arrive, also while the copy ticks, so only
        a copy that is not executed may receive updates yet.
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

    published_change_block_count: int = field(init=False, default=0)
    """
    How many blocks of :attr:`statechart` were published or left to its document.
    """

    published_node_states: ReportedNodeStates | None = field(init=False, default=None)
    """
    The states of the nodes of :attr:`statechart` published last; ``None`` until the
    first are published.
    """

    _sequence_numbers_of_earlier_statecharts: dict[UUID, int] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The position of the message published last in the stream of every statechart kept in
    step before :attr:`statechart`, by statechart id.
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
        Holds the updates back until this copy and the :attr:`required_participants`
        caught up with what they require.
        """
        self._held_back_messages = HeldBackMessages(
            participants=[self, *self.required_participants]
        )

    def start_synchronizing(self, *, statechart: Statechart) -> None:
        """
        Keep `statechart` in step from now on, in the stream of its id, after the blocks
        it holds now, which are left to the document it was handed over in.

        A statechart whose id was kept in step before continues that stream, so that a
        copy which followed an earlier run follows this one too.
        """
        with self._publication_lock:
            if self.statechart is not None:
                self._sequence_numbers_of_earlier_statecharts[
                    self.statechart.statechart_id
                ] = self.published_sequence_number
            self.statechart = statechart
            self.published_sequence_number = (
                self._sequence_numbers_of_earlier_statecharts.get(
                    statechart.statechart_id, 0
                )
            )
            self.published_change_block_count = len(
                statechart.structure_change_recorder.change_blocks
            )
            self.published_node_states = None

    @property
    def origin(self) -> MessageOrigin:
        """
        :raises NoStatechartSynchronizedError: If no statechart is kept in step yet.
        """
        if self.statechart is None:
            raise NoStatechartSynchronizedError()
        return MessageOrigin(sender=self.sender, model_id=self.statechart.statechart_id)

    # %% publishing

    @abstractmethod
    def publish(self, *, message: Message) -> None:
        """
        Number `message` as the next message of this stream and send it to the
        synchronizer of every other copy.
        """
        raise NotImplementedError

    def publish_changes(self, *, tick_count: int) -> None:
        """
        Publish the :meth:`take_unpublished_updates`, in order.

        :param tick_count: The tick the states are taken at.
        """
        for update in self.take_unpublished_updates(tick_count=tick_count):
            self.publish(message=update)

    def take_unpublished_updates(self, *, tick_count: int) -> list[StatechartUpdate]:
        """
        :param tick_count: The tick the states are taken at.
        :return: One update per block :attr:`statechart` made since the last call, the
            last of them also carrying the states, or a single update with the states
            if only they changed. Each requires what this copy applied of the other
            copies of :attr:`statechart` and what the :attr:`required_participants`
            contain now.
        """
        change_blocks = self.statechart.structure_change_recorder.change_blocks
        made_blocks = [
            block.create_structure_copy()
            for block in change_blocks[self.published_change_block_count :]
            if not block.was_received
        ]
        self.published_change_block_count = len(change_blocks)
        node_states = ReportedNodeStates.from_statechart(
            statechart=self.statechart,
            tick_count=tick_count,
            position=StreamPosition(origin=self.origin),
        )
        if (
            not made_blocks
            and self.published_node_states is not None
            and node_states.reports_same_states_as(other=self.published_node_states)
        ):
            return []
        self.published_node_states = node_states
        required_positions = [
            *(
                position
                for position in self.applied_positions
                if position.origin.model_id == self.statechart.statechart_id
            ),
            *(
                position
                for participant in self.required_participants
                for position in participant.contained_positions
            ),
        ]
        updates = [
            StatechartUpdate(
                position=StreamPosition(origin=self.origin),
                required_positions=required_positions,
                change_block=block,
            )
            for block in made_blocks
        ] or [
            StatechartUpdate(
                position=StreamPosition(origin=self.origin),
                required_positions=required_positions,
            )
        ]
        updates[-1].node_states = node_states
        return updates

    def before_compile(self, *, executor: Executor) -> None:
        """
        Keeps the statechart the executor compiles in step, see
        :meth:`start_synchronizing`, unless it is kept in step already, as when an
        executor takes a statechart to prepare it and again to compile it.
        """
        if executor.statechart is self.statechart:
            return
        self.start_synchronizing(statechart=executor.statechart)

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

    # %% applying the updates of the other copies

    def receive(self, *, received: ReceivedMessage) -> None:
        """
        Apply `received` once the process caught up with what it requires, and every
        update held back that it no longer waits for.

        An update of another statechart, or one arriving before a statechart is kept in
        step, is ignored.
        """
        if (
            self.statechart is None
            or received.position.origin.model_id != self.statechart.statechart_id
        ):
            return
        self._held_back_messages.hold(received=received)
        self.apply_ready_messages()

    def apply_ready_messages(self) -> None:
        """
        Apply the updates held back whose required positions the process caught up with,
        in the order they arrived, leaving out those this copy already contains.

        :raises ReportedNodeNotInStatechartError: If an update reports the states of a
            node the copy does not hold.
        """
        with self._application_lock:
            for received in self._held_back_messages.release_ready_messages():
                if self.has_caught_up_with(position=received.position):
                    continue
                update = from_json(
                    received.content,
                    **WorldEntityWithIDKwargsTracker.from_world(
                        world=self.statechart.context.world
                    ).create_kwargs(),
                    **DeserializedNodeTracker.from_statechart(
                        statechart=self.statechart
                    ).create_kwargs(),
                )
                update.apply(statechart=self.statechart)
                self.record_applied(position=received.position)
