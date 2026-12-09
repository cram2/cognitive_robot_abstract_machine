"""
Copies of a statechart in several processes kept in step: each copy publishes the
changes it made as a stream of updates and applies the updates of the other copies.

What carries the updates between processes is left to a subclass of
:class:`StatechartSynchronizer`, which hands them to the synchronizer of every other
copy.
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from uuid import UUID

from typing_extensions import Iterator

from cramph.exceptions import NoStatechartSynchronizedError
from cramph.executor import Executor, StatechartExecutor, TickingExecutorExtension
from cramph.node import DeserializedNodeTracker
from cramph.reported_statechart import ReportedNodeStates
from cramph.statechart import Statechart
from cramph.statechart_changes import StatechartChangeBlock
from krrood.adapters.json_serializer import from_json
from krrood.exceptions import DataclassException
from krrood_synchronization.exceptions import DivergedFromPublisherError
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
class StatechartSynchronizer(ReceivingParticipant, TickingExecutorExtension, ABC):
    """
    Keeps a copy of a statechart in step with its other copies: publishes what the copy
    changed when compiled, ticked or stopped, and applies only the updates of the other
    copies, each once the process caught up with what it requires.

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

    update_poll_interval: timedelta = timedelta(seconds=0.01)
    """
    The time between two looks at whether the copy caught up, see
    :meth:`wait_for_update`.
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
            participants=[self, *self.required_participants]
        )

    def start_synchronizing(self, *, statechart: Statechart) -> None:
        """
        Keep `statechart` in step from now on, after the blocks it holds now, which are
        left to the document it was handed over in.

        It continues the stream of its id where an earlier run left it, and drops the
        updates held back and the divergences of the previous statechart.
        """
        with self._publication_lock, self._application_lock:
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
        with self._application_lock:
            if (
                self.statechart is None
                or received.position.origin.model_id != self.statechart.statechart_id
            ):
                return
            self._held_back_messages.hold(received=received)
        self.apply_ready_messages()

    @contextmanager
    def holding_updates_back(self) -> Iterator[None]:
        """
        Apply no update to the copy within this block, so that the copy can be changed
        meanwhile; an update received meanwhile is applied once the block ends.
        """
        with self._application_lock:
            yield

    def wait_for_update(self, *, position: StreamPosition, timeout: timedelta) -> bool:
        """
        Wait until this copy applied the update published at `position` and those before
        it, applying the updates held back as the process catches up with what they
        require.

        :return: Whether they were applied before `timeout` passed and while no update
            of the publisher of `position` failed to apply.
        """
        deadline = time.monotonic() + timeout.total_seconds()
        while True:
            self.apply_ready_messages()
            if self.has_caught_up_with(position=position):
                return True
            if (
                self.divergence_from(publisher=position.origin) is not None
                or time.monotonic() >= deadline
            ):
                return False
            time.sleep(self.update_poll_interval.total_seconds())

    def apply_ready_messages(self) -> None:
        """
        Apply the updates held back whose required positions the process caught up with,
        in the order they arrived, leaving out those this copy already contains.

        An update that cannot be applied, such as one reporting the states of a node the
        copy does not hold, is recorded as a divergence from its publisher, see
        :meth:`record_divergence`, and the updates behind it are still applied.
        """
        with self._application_lock:
            while (
                received := self._held_back_messages.release_next_ready_message()
            ) is not None:
                if self.has_caught_up_with(position=received.position):
                    continue
                self._apply_or_record_divergence(received=received)

    def _apply_or_record_divergence(self, *, received: ReceivedMessage) -> None:
        """
        Apply `received` to the copy, or record it as a divergence from its publisher if
        it cannot be applied.

        .. warning:: An update that fails part-way stays applied as far as it got.
        """
        try:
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
        except DataclassException as error:
            self.record_divergence(
                divergence=DivergedFromPublisherError(
                    position=received.position, raised_from=error
                )
            )
            return
        self.record_applied(position=received.position)
