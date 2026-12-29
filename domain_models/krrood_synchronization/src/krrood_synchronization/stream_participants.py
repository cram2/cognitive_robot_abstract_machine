"""
What a process that publishes or receives a stream of messages keeps track of: how far
it published, and how far it caught up with every other publisher.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from uuid import UUID

from typing_extensions import Callable, Iterator

from krrood.exceptions import DataclassException
from krrood_synchronization.exceptions import DivergedFromPublisherError
from krrood_synchronization.messages import (
    Message,
    MessageOrigin,
    ReceivedMessage,
    StreamPosition,
)
from krrood.patterns.interface import Interface

# %% publishing


class PublicationProgress(Interface):
    """
    Reports how far its own changes were published to the other processes.

    Whoever hands out a :class:`StreamPosition` of its own stream tells others what they
    have to catch up with before they may read the model it publishes.
    """

    published_sequence_number: int
    """
    Position of the message that was published last, zero before the first one.
    """

    @property
    @abstractmethod
    def latest_published_position(self) -> StreamPosition:
        """
        The position of the last published message, together with its publisher.
        """
        raise NotImplementedError


@dataclass(kw_only=True)
class StreamPublisher(PublicationProgress, ABC):
    """
    Publishes a stream of messages and numbers each message by its position in it.

    Thread-safe: messages may be numbered on several threads while others read how far it
    published.
    """

    published_sequence_number: int = field(default=0, init=False)
    """
    Position of the message that was numbered last.
    """

    _publication_lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False
    )
    """
    Keeps two messages from being given the same position.
    """

    @property
    @abstractmethod
    def origin(self) -> MessageOrigin:
        """
        The publisher every message of this stream comes from.
        """
        raise NotImplementedError

    @property
    def latest_published_position(self) -> StreamPosition:
        return StreamPosition(
            origin=self.origin, sequence_number=self.published_sequence_number
        )

    def assign_next_sequence_number(self, *, message: Message) -> None:
        """
        Give ``message`` the position after the message numbered last.

        Call it right before ``message`` is sent, in the order the messages are sent.
        """
        with self.numbering_as_next(message=message):
            pass

    @contextmanager
    def numbering_as_next(self, *, message: Message) -> Iterator[None]:
        """
        Give ``message`` the position after the message numbered last, and count it as
        numbered only once the block ends without raising, so that a message that could
        not be sent leaves its position to the next one.
        """
        with self._publication_lock:
            message.position = replace(
                message.position, sequence_number=self.published_sequence_number + 1
            )
            yield
            self.published_sequence_number = message.position.sequence_number


# %% receiving


@dataclass(kw_only=True)
class LostMessages:
    """
    Messages of a publisher that never arrived, found because a later one did.
    """

    publisher: MessageOrigin
    """
    The publisher whose messages were lost.
    """

    first_sequence_number: int
    """
    The position of the first lost message.
    """

    last_sequence_number: int
    """
    The position of the last lost message.
    """


@dataclass(kw_only=True)
class StreamReceiver:
    """
    Receives the streams of other publishers and remembers, per publisher, how far it
    received them, how far it applied them and which message it could not apply.

    Thread-safe: messages may be received and applied on different threads while others
    ask how far it caught up.
    """

    _received_sequence_numbers: dict[MessageOrigin, int] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The position of the message received last, per publisher.
    """

    _applied_sequence_numbers: dict[MessageOrigin, int] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The highest position applied so far, per publisher.
    """

    _divergences: dict[MessageOrigin, DivergedFromPublisherError] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The first message that could not be applied, per publisher this copy may differ from
    since.
    """

    _reception_lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False
    )
    """
    Guards the received and applied positions and the divergences.
    """

    def record_received(self, *, position: StreamPosition) -> LostMessages | None:
        """
        Remember that the message at ``position`` arrived.

        :param position: The position of a message just received.
        :return: The messages of its publisher between the one received before and this
            one, or ``None`` if none are missing.
        """
        publisher = position.origin
        with self._reception_lock:
            last_received = self._received_sequence_numbers.get(publisher)
            self._received_sequence_numbers[publisher] = position.sequence_number
        if last_received is None or position.sequence_number <= last_received + 1:
            return None
        return LostMessages(
            publisher=publisher,
            first_sequence_number=last_received + 1,
            last_sequence_number=position.sequence_number - 1,
        )

    def record_applied(self, *, position: StreamPosition) -> None:
        """
        Remember that everything up to ``position`` was applied.

        Call it when a message is applied rather than when it is received, so that a
        buffered message does not count as caught up with.
        """
        with self._reception_lock:
            self._applied_sequence_numbers[position.origin] = max(
                self._applied_sequence_numbers.get(position.origin, 0),
                position.sequence_number,
            )

    def has_applied(self, *, position: StreamPosition) -> bool:
        """
        Whether everything up to ``position`` was applied.

        A publisher never heard from counts as being at the start of its stream. A
        publisher a message of which could not be applied is not caught up with, see
        :meth:`divergence_from`.
        """
        with self._reception_lock:
            if position.origin in self._divergences:
                return False
            return self.contains(position=position)

    def contains(self, *, position: StreamPosition) -> bool:
        """
        Whether this copy already holds the change published at ``position``, so that
        its message must not be applied again.

        Unlike :meth:`has_applied`, a publisher this copy diverged from is not treated
        differently.
        """
        with self._reception_lock:
            applied = self._applied_sequence_numbers.get(position.origin, 0)
        return applied >= position.sequence_number

    @property
    def applied_positions(self) -> list[StreamPosition]:
        """
        The highest position applied so far of each publisher, see
        :meth:`record_applied`.
        """
        with self._reception_lock:
            return [
                StreamPosition(origin=publisher, sequence_number=sequence_number)
                for publisher, sequence_number in self._applied_sequence_numbers.items()
            ]

    def record_divergence(self, *, divergence: DivergedFromPublisherError) -> None:
        """
        Remember that a message could not be applied, unless an earlier message of the
        same publisher could not be applied either.
        """
        with self._reception_lock:
            self._divergences.setdefault(divergence.position.origin, divergence)

    def apply_or_record_divergence(
        self, *, received: ReceivedMessage, apply: Callable[..., None]
    ) -> DivergedFromPublisherError | None:
        """
        Apply `received` unless this copy :meth:`contains` it already, and remember it
        as a divergence from its publisher if it cannot be applied, see
        :meth:`record_divergence`.

        .. warning:: A message that fails part-way stays applied as far as it got.

        :param received: A message of another publisher.
        :param apply: Applies the message, called with ``received=``; raises a
            :class:`~krrood.exceptions.DataclassException` if it cannot.
        :return: The divergence the message caused, or ``None`` if it was applied or
            this copy already contained it.
        """
        if self.contains(position=received.position):
            return None
        try:
            apply(received=received)
        except DataclassException as error:
            divergence = DivergedFromPublisherError(
                position=received.position, raised_from=error
            )
            self.record_divergence(divergence=divergence)
            return divergence
        return None

    def divergence_from(
        self, *, publisher: MessageOrigin
    ) -> DivergedFromPublisherError | None:
        """
        :param publisher: Another publisher.
        :return: The first message of ``publisher`` that could not be applied since this
            copy last caught up with it in full, or ``None`` if every one was applied.
        """
        with self._reception_lock:
            return self._divergences.get(publisher)

    def forget_divergence_from(self, *, publisher: MessageOrigin) -> None:
        """
        Count ``publisher`` as caught up with again, once this copy was made equal to
        the publisher's, for example by fetching it again.
        """
        with self._reception_lock:
            self._divergences.pop(publisher, None)

    def forget_divergences(self) -> None:
        """
        Count every publisher as caught up with again, once this copy was replaced by
        one that every publisher holds as well.
        """
        with self._reception_lock:
            self._divergences.clear()

    def forget_divergences_from_same_model(self, *, publisher: MessageOrigin) -> None:
        """
        Count every publisher that shares its copy of the model with ``publisher`` as
        caught up with again, once this copy was replaced by that copy.
        """
        with self._reception_lock:
            caught_up = [
                diverged
                for diverged in self._divergences
                if diverged.publishes_same_model_copy_as(other=publisher)
            ]
            for diverged in caught_up:
                del self._divergences[diverged]


# %% publishing and receiving


@dataclass(kw_only=True)
class StreamParticipant(StreamPublisher, StreamReceiver, ABC):
    """
    Publishes the changes of its copy of a model and receives those of the other copies,
    so its copy contains both.
    """

    @property
    def contained_positions(self) -> list[StreamPosition]:
        """
        The position of the last change of each publisher this copy contains: its own
        publications and what it applied of the others.
        """
        positions = self.applied_positions
        if self.published_sequence_number > 0:
            positions.append(self.latest_published_position)
        return positions

    def has_caught_up_with(self, *, position: StreamPosition) -> bool:
        """
        Whether this copy contains the change published at ``position``, either because
        it published it or because it applied it, see :meth:`has_applied`.
        """
        if position.origin == self.origin:
            return position.sequence_number <= self.published_sequence_number
        return self.has_applied(position=position)


@dataclass(kw_only=True)
class ReceivingParticipant(StreamParticipant, ABC):
    """
    A participant that is handed the messages the copies of its model in other processes
    publish.
    """

    @abstractmethod
    def receive(self, *, received: ReceivedMessage) -> None:
        """
        Apply `received`, now or once it can be.

        :param received: A message of another copy, not yet built against the model.
        :raises DataclassException: If the message cannot be applied to this copy.
        """
        raise NotImplementedError


# %% holding messages back


@dataclass(kw_only=True)
class HeldBackMessages:
    """
    Holds received messages back until the participants of the process caught up with
    every position they require, see
    :attr:`~krrood_synchronization.messages.Message.required_positions`, and releases
    them one at a time, in the order they were received.

    Thread-safe: messages may be held on one thread while they are released on another.
    """

    participants: list[StreamParticipant]
    """
    The participants of the process, any of which may have caught up with a required
    position.
    """

    waits_for_unkept_models: bool = True
    """
    Whether a message waits for the positions it requires of models none of
    :attr:`participants` keeps a copy of, which it never catches up with; a process
    observing a model without the models it builds on releases messages without them.
    """

    _messages: list[ReceivedMessage] = field(
        default_factory=list, init=False, repr=False
    )
    """
    The messages held back, in the order they were received.
    """

    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    """
    Guards :attr:`_messages`.
    """

    def hold(self, *, received: ReceivedMessage) -> None:
        """
        Hold ``received`` back until it is released by
        :meth:`release_next_ready_message`.
        """
        with self._lock:
            self._messages.append(received)

    def release_next_ready_message(self) -> ReceivedMessage | None:
        """
        :return: The message held back longest, if the participants caught up with its
            required positions, or ``None``, in which case every message received after
            it keeps waiting too.
        """
        with self._lock:
            if not self._messages or not self.has_caught_up_with_all(
                positions=self._messages[0].required_positions
            ):
                return None
            return self._messages.pop(0)

    def has_caught_up_with_all(self, *, positions: list[StreamPosition]) -> bool:
        """
        :return: Whether some participant caught up with each of ``positions``.
        """
        return all(
            any(
                participant.has_caught_up_with(position=position)
                for participant in self.participants
            )
            for position in positions
            if self.waits_for_unkept_models
            or self._is_kept(model_id=position.origin.model_id)
        )

    def _is_kept(self, *, model_id: UUID) -> bool:
        """
        :return: Whether one of :attr:`participants` keeps a copy of the model
            `model_id`.
        """
        return any(
            participant.origin.model_id == model_id for participant in self.participants
        )
