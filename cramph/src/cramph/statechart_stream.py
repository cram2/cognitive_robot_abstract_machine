"""
A statechart published as a stream of updates, and a copy that follows the stream.

What carries the updates between processes is left to a subclass of
:class:`StatechartPublisher`, which hands them to the :class:`StatechartFollower` of
every copy.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import cached_property

from cramph.executor import StatechartExecutor, TickingExecutorExtension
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
    StreamPublisher,
    StreamReceiver,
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


# %% publishing


@dataclass(kw_only=True)
class StatechartPublisher(StreamPublisher, TickingExecutorExtension, ABC):
    """
    Publishes the blocks of changes a statechart makes and the states of its nodes once
    it compiled, after every tick and once a run stopped.

    The blocks the statechart closed before this publisher was created are left to the
    document the statechart was handed over in.
    """

    sender: Sender
    """
    The node of the process that publishes the updates.
    """

    statechart: Statechart
    """
    The statechart whose changes are published.
    """

    required_participants: list[StreamParticipant] = field(default_factory=list)
    """
    The participants of the other streams of the process, such as the synchronizer of
    its world, whose contained positions every update requires, since a block may refer
    to what they changed.
    """

    published_change_block_count: int = field(init=False)
    """
    How many blocks of :attr:`statechart` were published or left to its document.
    """

    published_history_length: int = field(init=False)
    """
    The length of the history of :attr:`statechart` when its states were published
    last, which grows whenever they change.
    """

    def __post_init__(self) -> None:
        """
        Starts the stream after the blocks and the states :attr:`statechart` holds now.
        """
        self.published_change_block_count = len(
            self.statechart.structure_change_recorder.change_blocks
        )
        self.published_history_length = len(self.statechart.state_history)

    @cached_property
    def origin(self) -> MessageOrigin:
        return MessageOrigin(sender=self.sender, model_id=self.statechart.statechart_id)

    @abstractmethod
    def publish(self, *, message: Message) -> None:
        """
        Number `message` as the next message of this stream and send it to every
        follower.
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
            last of them also carrying the states if they or the structure changed, or
            a single update with the states, each requiring what the
            :attr:`required_participants` contain now.
        """
        change_blocks = self.statechart.structure_change_recorder.change_blocks
        made_blocks = [
            block.create_structure_copy()
            for block in change_blocks[self.published_change_block_count :]
            if not block.was_received
        ]
        self.published_change_block_count = len(change_blocks)
        required_positions = [
            position
            for participant in self.required_participants
            for position in participant.contained_positions
        ]
        updates = [
            StatechartUpdate(
                position=StreamPosition(origin=self.origin),
                required_positions=required_positions,
                change_block=block,
            )
            for block in made_blocks
        ]
        history_length = len(self.statechart.state_history)
        if history_length == self.published_history_length and not made_blocks:
            return updates
        self.published_history_length = history_length
        if not updates:
            updates.append(
                StatechartUpdate(
                    position=StreamPosition(origin=self.origin),
                    required_positions=required_positions,
                )
            )
        updates[-1].node_states = ReportedNodeStates.from_statechart(
            statechart=self.statechart,
            tick_count=tick_count,
            position=StreamPosition(origin=self.origin),
        )
        return updates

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


# %% following


@dataclass(kw_only=True)
class StatechartFollower(StreamReceiver):
    """
    Applies the updates published for a statechart to a copy of it as they arrive, each
    once, and each only once the process caught up with what it requires.
    """

    statechart: Statechart
    """
    The copy the updates are applied to.
    """

    required_participants: list[StreamParticipant] = field(default_factory=list)
    """
    The participants of the other streams of the process, such as the synchronizer of
    its world, any of which may have caught up with what an update requires.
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
        Holds the updates back until the :attr:`required_participants` caught up.
        """
        self._held_back_messages = HeldBackMessages(
            participants=self.required_participants
        )

    def receive(self, *, received: ReceivedMessage) -> None:
        """
        Apply `received` once the process caught up with what it requires, and every
        update held back that it no longer waits for; an update of another statechart is
        ignored.
        """
        if received.position.origin.model_id != self.statechart.statechart_id:
            return
        self._held_back_messages.hold(received=received)
        self.apply_ready_messages()

    def apply_ready_messages(self) -> None:
        """
        Apply the updates held back whose required positions the process caught up
        with, in the order they arrived, leaving out those already applied.

        :raises ReportedNodeNotInStatechartError: If an update reports the states of a
            node the copy does not hold.
        """
        with self._application_lock:
            for received in self._held_back_messages.release_ready_messages():
                if self.contains(position=received.position):
                    continue
                update = from_json(
                    received.content,
                    **WorldEntityWithIDKwargsTracker.from_world(
                        self.statechart.context.world
                    ).create_kwargs(),
                    **DeserializedNodeTracker.from_statechart(
                        statechart=self.statechart
                    ).create_kwargs(),
                )
                if update.change_block is not None:
                    update.change_block.apply(statechart=self.statechart)
                if update.node_states is not None:
                    update.node_states.apply_to(statechart=self.statechart)
                self.record_applied(position=received.position)
