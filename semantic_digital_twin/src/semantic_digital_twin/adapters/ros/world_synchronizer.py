"""
Keeping worlds in several processes in step over ROS: each world publishes its model and
state changes, and applies the changes the other worlds publish.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from numbers import Real
from uuid import UUID

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session
from typing_extensions import Any, Iterator

from krrood.adapters.json_serializer import from_json
from krrood.ormatic.data_access_objects.helper import to_data_access_object
from krrood_synchronization.messages import Message, ReceivedMessage, StreamPosition
from krrood_synchronization.ros.topic_synchronizer import TopicSynchronizer
from semantic_digital_twin.adapters.ros.exceptions import (
    WorldUpdateReferencesUnknownEntityError,
)
from semantic_digital_twin.adapters.ros.messages import (
    LoadModel,
    ModificationBlock,
    WorldStateUpdate,
    WorldUpdate,
)
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.callbacks.callback import (
    ModelChangeCallback,
    StateChangeCallback,
)
from semantic_digital_twin.exceptions import (
    ApplyMissedMessagesWhileWorldIsBeingModifiedError,
    MissingPublishChangesKWARG,
    StateUpdateContainsNonNumericValuesError,
    StateUpdateContainsUnknownDegreesOfFreedomError,
    WorldEntityWithIDNotInKwargs,
    WorldHasMultipleSynchronizersError,
    WorldHasNoSynchronizerError,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_modification import (
    AddDegreeOfFreedomModification,
    RemoveDegreeOfFreedomModification,
)
from semantic_digital_twin.world_description.world_entity import (
    WorldEntityWithClassBasedID,
)


@dataclass(kw_only=True)
class Synchronizer(TopicSynchronizer, WorldEntityWithClassBasedID):
    """
    Keeps a world in step with its copies in other processes over a ROS topic.

    Every published message carries its position in this synchronizer's stream, and
    every applied message is remembered per publisher, so that two processes can tell
    each other what to catch up with without comparing world models they cannot compare.
    """

    @property
    def model_id(self) -> UUID:
        return self._world._id

    @contextmanager
    def publishing_in_order(self) -> Iterator[None]:
        """
        :meth:`TopicSynchronizer.publishing_in_order`, but in the stream of publications
        of the whole world, which every synchronizer of the world shares.
        """
        with self._world.get_world_model_manager().publishing_in_order():
            yield

    def build_message(self, *, received: ReceivedMessage) -> Message:
        """
        :param received: A message of another synchronizer.
        :return: The message built against the world as it is now.
        :raises WorldUpdateReferencesUnknownEntityError: If the message refers to an
            entity the world does not have.
        """
        with self._world._world_lock:
            tracker = WorldEntityWithIDKwargsTracker.from_world(world=self._world)
            try:
                return from_json(received.content, **tracker.create_kwargs())
            except WorldEntityWithIDNotInKwargs as unknown_entity:
                raise WorldUpdateReferencesUnknownEntityError(
                    sender=received.position.origin.sender,
                    entity_id=unknown_entity.key,
                    entity_name=unknown_entity.world_entity_name,
                ) from unknown_entity


@dataclass(kw_only=True)
class ModelReloadSynchronizer(Synchronizer):
    """
    Synchronizes the model reloading process across different systems using ROS
    messaging. The database must be the same across the different processes, otherwise
    the synchronizer will fail.

    Use this when you did changes to the model that cannot be communicated via the
    ModelSynchronizer and hence need to force all processes to load your world model.
    Note that this may take a couple of seconds.
    """

    session: Session = None
    """
    The session used to perform persistence interaction.
    """

    topic_name: str = "/semantic_digital_twin/reload_model"

    defer_incoming_reloads: bool = False
    """
    If ``True``, an incoming reload is remembered instead of applied on the receiving
    thread.

    Use this when another thread owns the world and has to decide itself when it may be
    replaced, for example a controller that must not have the world changed under a
    running motion.
    """

    pending_reload: LoadModel | None = field(default=None, init=False, repr=False)
    """
    The reload that was received but not applied yet.

    Only the most recent one is kept, because a reload replaces the whole world model
    and therefore makes every earlier request obsolete.
    """

    def __post_init__(self):
        super().__post_init__()

    @property
    def has_pending_reload(self) -> bool:
        """
        Whether a reload is waiting to be applied.
        """
        return self.pending_reload is not None

    def publish_reload_model(self):
        """
        Save the current world model to the database and publish the primary key to the
        ROS topic such that other processes can subscribe to the model changes and
        update their worlds.
        """
        from semantic_digital_twin.orm.ormatic_interface import WorldMappingDAO  # type: ignore

        dao = to_data_access_object(source_object=self._world)
        self.session.add(dao)
        self.session.commit()
        message = LoadModel(
            primary_key=dao.database_id, position=StreamPosition(origin=self.origin)
        )
        self.publish(message=message)

    def _handle_received_message(self, *, received: ReceivedMessage) -> None:
        reload = self.build_message(received=received)
        if self.defer_incoming_reloads:
            self.pending_reload = reload
            return
        self.apply_reload(msg=reload)

    def apply_pending_reload(self):
        """
        Apply the reload that was deferred, if there is one.
        """
        if self.pending_reload is None:
            return
        message = self.pending_reload
        self.pending_reload = None
        self.apply_reload(msg=message)

    def apply_reload(self, *, msg: LoadModel) -> None:
        """
        Update the world with the new model by fetching it from the database.

        :param msg: The message containing the primary key of the model to be fetched.
        """
        from semantic_digital_twin.orm.ormatic_interface import WorldMappingDAO

        query = select(WorldMappingDAO).where(
            WorldMappingDAO.database_id == msg.primary_key
        )
        new_world = self.session.scalars(query).one().from_data_access_object()
        self._world._replace_with(other=new_world)
        self.record_applied(position=msg.position)
        for synchronizer in [
            self,
            *WorldSynchronizer.all_callbacks_of_this_type_from_world(world=self._world),
        ]:
            synchronizer.forget_divergences_from_same_model(
                publisher=msg.position.origin
            )


@dataclass(kw_only=True, eq=False)
class WorldSynchronizer(Synchronizer, ModelChangeCallback, StateChangeCallback):
    """
    Single ``/world_sync`` topic synchronizer for ordered model + state delivery.

    Publishing both model and state updates on the **same** ROS topic provides DDS FIFO
    ordering guarantees — a model update published before a state update will always be
    received first, eliminating the cross-topic race that causes ``KeyError`` when state
    messages arrive before the model update that introduced the referenced DOF UUIDs.
    """

    topic_name: str = "/semantic_digital_twin/world_sync"

    defer_incoming_updates: bool = False
    """
    If ``True``, incoming messages are buffered instead of applied on the subscription
    thread.

    Outgoing publishing is unaffected, unlike with ``pause()``. Use this when another
    thread owns the world and has to decide itself when an update may be applied, for
    example a controller that must not have the world changed under a running motion.
    """

    missed_messages: list[ReceivedMessage] = field(
        default_factory=list, init=False, repr=False
    )
    """
    Buffer for messages that were received but not applied yet, each built against the
    world only when it is applied, so it may refer to what an earlier one introduces.

    These messages can be applied later by calling ``apply_missed_messages()`` or, up to
    the next model modification, ``apply_missed_state_updates()``.
    """

    _missed_message_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    """
    Guards ``missed_messages``.

    The subscription thread appends while the owning thread drains. Deliberately not
    ``_world_lock``: receiving a message must never wait for the world.
    """

    @classmethod
    def from_world(cls, *, world: World) -> WorldSynchronizer:
        """
        The synchronizer that publishes the changes of ``world``.

        :raises WorldHasNoSynchronizerError: If the world publishes its changes nowhere.
        :raises WorldHasMultipleSynchronizersError: If several synchronizers publish the
            changes of the world, leaving it undecided which stream to refer to.
        """
        synchronizers = cls.all_callbacks_of_this_type_from_world(world=world)
        if not synchronizers:
            raise WorldHasNoSynchronizerError(world=world)
        if len(synchronizers) > 1:
            raise WorldHasMultipleSynchronizersError(
                world=world, synchronizer_count=len(synchronizers)
            )
        return synchronizers[0]

    def __post_init__(self) -> None:
        """
        Connect to the topic and start listening to the changes of the world.
        """
        # Called explicitly instead of via super(): TopicSynchronizer does not chain to its
        # own base, so only naming both branches of the MRO runs the ros setup and the
        # callback registration.
        Synchronizer.__post_init__(self)
        ModelChangeCallback.__post_init__(self)

    def on_model_change(
        self, *, publish_changes: bool | None = None, **kwargs: Any
    ) -> None:
        """
        Send the modification block the world just recorded to the other synchronizers,
        together with every position, including those written inside the block.

        Implements
        :meth:`~semantic_digital_twin.callbacks.callback.ModelChangeCallback.on_model_change`.

        :param publish_changes: Whether this modification may leave the world.
        :raises MissingPublishChangesKWARG: If the notification did not say whether to
            publish.
        """
        if publish_changes is None:
            raise MissingPublishChangesKWARG(kwargs=kwargs)
        if not publish_changes:
            return

        model_block = ModificationBlock(
            position=StreamPosition(origin=self.origin),
            modifications=self._world.get_world_model_manager().model_modification_blocks[
                -1
            ],
        )
        positions = self._world.state.to_uuid_position_dict()
        state_message = WorldStateUpdate(
            position=StreamPosition(origin=self.origin),
            ids=list(positions.keys()),
            states=list(positions.values()),
        )
        update = WorldUpdate(
            position=StreamPosition(origin=self.origin),
            modification_block=model_block,
            state_update=state_message,
        )
        self._publish_or_defer(update=update)
        self.update_previous_world_state()

    def on_state_change(
        self, *, publish_changes: bool | None = None, **kwargs: Any
    ) -> None:
        """
        Send the positions that moved since the last message to the other synchronizers.

        Implements
        :meth:`~semantic_digital_twin.callbacks.callback.StateChangeCallback.on_state_change`.

        :param publish_changes: Whether this state change may leave the world.
        :raises MissingPublishChangesKWARG: If the notification did not say whether to
            publish.
        """
        if publish_changes is None:
            raise MissingPublishChangesKWARG(kwargs=kwargs)
        if not publish_changes:
            return

        changes = self.compute_state_changes()
        if not changes:
            return

        state_message = WorldStateUpdate(
            position=StreamPosition(origin=self.origin),
            ids=list(changes.keys()),
            states=list(changes.values()),
        )
        update = WorldUpdate(
            position=StreamPosition(origin=self.origin), state_update=state_message
        )
        self._publish_or_defer(update=update)
        self.update_previous_world_state()

    def _publish_or_defer(self, *, update: WorldUpdate) -> None:
        """
        Publish ``update`` now, or, while a modification of the world is ending, once
        that modification has released the world lock, in the order the updates came.
        """
        if self._world.world_is_being_modified:
            self._world.get_world_model_manager().pending_publications.append(
                lambda: self.publish(message=update)
            )
        else:
            self.publish(message=update)

    def compute_state_changes(self) -> dict[UUID, float]:
        """
        Return only DOF positions that changed since the last snapshot.
        """
        degree_of_freedom_identifiers = self._world.state.keys()
        current_positions = self._world.state.positions
        previous_positions = self.previous_world_state_data

        if previous_positions.shape != current_positions.shape:
            return {
                identifier: float(value)
                for identifier, value in zip(
                    degree_of_freedom_identifiers, current_positions
                )
            }

        changed_mask = ~np.isclose(
            current_positions, previous_positions, rtol=1e-8, atol=1e-12, equal_nan=True
        )
        if not np.any(changed_mask):
            return {}

        changed_indices = np.nonzero(changed_mask)[0]
        return {
            degree_of_freedom_identifiers[index]: float(current_positions[index])
            for index in changed_indices
        }

    def _handle_received_message(self, *, received: ReceivedMessage) -> None:
        with self._missed_message_lock:
            is_buffered = self._is_paused or self.defer_incoming_updates
            if is_buffered:
                self.missed_messages.append(received)
        if is_buffered:
            return
        self.apply_message(message=self.build_message(received=received))

    def stop_deferring_incoming_updates(self) -> None:
        """
        Apply the buffered messages, and every later message as it arrives, in the order
        they were published.
        """
        with self._world._world_lock:
            with self._missed_message_lock:
                self.defer_incoming_updates = False
            self.apply_missed_messages()

    @property
    def has_buffered_model_modification(self) -> bool:
        """
        Whether any buffered message carries a model modification.

        A model modification invalidates anything compiled against the current world
        structure, so an owner of the world uses this to decide whether it can keep
        going.
        """
        with self._missed_message_lock:
            return any(
                WorldUpdate.carries_model_modification(received=message)
                for message in self.missed_messages
            )

    def apply_message(self, *, message: WorldUpdate) -> None:
        """
        Apply the model change of ``message`` and then its state, as one modification.

        No other thread and no callback of the world sees the new model without the
        state that came with it. A state that cannot be applied leaves the model
        untouched too.
        """
        with self._world.modify_world(publish_changes=False):
            if message.state_update is not None:
                self._check_state_update(
                    state_update=message.state_update,
                    modification_block=message.modification_block,
                )
            if message.modification_block is not None:
                self._apply_model(modification_block_message=message.modification_block)
            if message.state_update is not None:
                self._apply_state(state_update_message=message.state_update)
            self.record_applied(position=message.position)

    def _apply_model(self, *, modification_block_message: ModificationBlock) -> None:
        """
        Applies the model and recompiles the world structure before applying the new
        state.
        """
        with self._world.modify_world(publish_changes=False):
            modification_block_message.modifications.apply(world=self._world)

    def _check_state_update(
        self,
        *,
        state_update: WorldStateUpdate,
        modification_block: ModificationBlock | None = None,
    ) -> None:
        """
        :param state_update: A received state.
        :param modification_block: The model modification received with it, whose
            degrees of freedom the state may already refer to.
        :raises StateUpdateContainsUnknownDegreesOfFreedomError: If the state refers to
            a degree of freedom the world will not hold.
        :raises StateUpdateContainsNonNumericValuesError: If a value is not a number.
        """
        known_identifiers = set(self._world.state.keys())
        if modification_block is not None:
            for modification in modification_block.modifications:
                match modification:
                    case AddDegreeOfFreedomModification():
                        known_identifiers.add(modification.degree_of_freedom.id)
                    case RemoveDegreeOfFreedomModification():
                        known_identifiers.discard(modification.degree_of_freedom_id)
        unknown_identifiers = [
            identifier
            for identifier in state_update.ids
            if identifier not in known_identifiers
        ]
        if unknown_identifiers:
            raise StateUpdateContainsUnknownDegreesOfFreedomError(
                unknown_identifiers=unknown_identifiers
            )
        non_numeric_states = [
            state for state in state_update.states if not isinstance(state, Real)
        ]
        if non_numeric_states:
            raise StateUpdateContainsNonNumericValuesError(
                non_numeric_states=non_numeric_states
            )

    def _apply_state(self, *, state_update_message: WorldStateUpdate) -> None:
        """
        Write the received positions to the degrees of freedom they name and announce
        them to the state change callbacks of the world.

        :raises StateUpdateContainsUnknownDegreesOfFreedomError: If the state refers to
            a degree of freedom the world does not hold.
        :raises StateUpdateContainsNonNumericValuesError: If a value is not a number.
        """
        with self._world._world_lock:
            self._check_state_update(state_update=state_update_message)
            indices = [
                self._world.state._index[identifier]
                for identifier in state_update_message.ids
            ]
            self._world.state._data[0, indices] = np.asarray(
                state_update_message.states, dtype=float
            )
            self.update_previous_world_state()
        self._world.notify_state_change(publish_changes=False)

    def apply_missed_messages(self):
        """
        Apply every buffered message.

        :raises ApplyMissedMessagesWhileWorldIsBeingModifiedError: If called while a
            ``modify_world`` context is active on this synchronizer's world.
        """
        self._apply_leading_messages(count=len(self.missed_messages))

    def apply_missed_state_updates(self):
        """
        Apply the buffered messages up to the next model modification.

        Everything from that modification onwards stays buffered, so the order in which
        the messages were published survives. Use this to keep consuming state while a
        model modification cannot be applied yet.

        :raises ApplyMissedMessagesWhileWorldIsBeingModifiedError: If called while a
            ``modify_world`` context is active on this synchronizer's world.
        """
        self._apply_leading_messages(count=self._count_leading_state_only_messages())

    def _count_leading_state_only_messages(self) -> int:
        """
        Number of buffered messages before the first one carrying a model modification.
        """
        with self._missed_message_lock:
            for position, message in enumerate(self.missed_messages):
                if WorldUpdate.carries_model_modification(received=message):
                    return position
            return len(self.missed_messages)

    def _apply_leading_messages(self, *, count: int) -> None:
        """
        Apply the first ``count`` buffered messages.

        Each message is applied independently so that model-change notifications fire
        between messages, which is required for state messages that follow model
        messages (``compiled_all_fks`` must exist before ``notify_state_change`` is
        called).

        A message that cannot be applied is reported as in :meth:`subscription_callback`
        and does not keep the messages after it from being applied.

        :raises ApplyMissedMessagesWhileWorldIsBeingModifiedError: If called while a
            ``modify_world`` context is active on this synchronizer's world.
        """
        if self._world.world_is_being_modified:
            raise ApplyMissedMessagesWhileWorldIsBeingModifiedError()
        with self._missed_message_lock:
            pending_messages = self.missed_messages[:count]
            if not pending_messages:
                return
            # Mutate in place instead of rebinding: the subscription thread appends to
            # the same list and its message must survive the drain.
            del self.missed_messages[: len(pending_messages)]
        # Hold the world lock across the whole batch so the buffered messages apply atomically: a
        # concurrent modify_world on another thread serializes behind it instead of interleaving.
        with self._world._world_lock:
            for message in pending_messages:
                self._handle_reporting_divergence(
                    received=message,
                    receiver=self,
                    handle=lambda *, received: self.apply_message(
                        message=self.build_message(received=received)
                    ),
                )

    def resume(self):
        """
        Resume publishing and subscribing.

        Missed messages are NOT applied automatically.
        """
        super().resume()

    def close(self):
        self.stop()
        super().close()
