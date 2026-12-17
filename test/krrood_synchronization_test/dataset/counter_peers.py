"""
A process that publishes a stream of counter readings and receives the streams of
others.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID, uuid4

from krrood.adapters.json_serializer import from_json
from krrood.exceptions import DataclassException
from krrood_synchronization.messages import (
    Message,
    MessageOrigin,
    ReceivedMessage,
    Sender,
    StreamPosition,
)
from krrood_synchronization.stream_participants import (
    ReceivingParticipant,
    StreamParticipant,
)

# %% messages


@dataclass(kw_only=True)
class CounterReading(Message):
    """
    A message that carries one reading of a counter.
    """

    reading: int
    """
    The value the counter showed.
    """


@dataclass(kw_only=True)
class ReadingNoSerializerKnows(Message):
    """
    A message that cannot be sent, because no serializer knows the value it carries.
    """

    value: object = field(default_factory=object)
    """
    A value of a type no serializer knows.
    """


# %% exceptions


@dataclass(kw_only=True)
class ReadingRefusedError(DataclassException):
    """
    Raised by a copy of a counter that cannot show any reading.
    """

    def error_message(self) -> str:
        return "This copy of the counter shows no reading."

    def suggest_correction(self) -> str:
        return "Use a copy that shows the readings it receives."


# %% participants


@dataclass(kw_only=True)
class CounterPeer(StreamParticipant):
    """
    A process that publishes its counter readings and receives those of others.
    """

    own_origin: MessageOrigin
    """
    The origin every reading of this process carries.
    """

    @property
    def origin(self) -> MessageOrigin:
        return self.own_origin

    def read_counter(self, *, reading: int) -> CounterReading:
        """
        :param reading: The value the counter shows.
        :return: The reading, numbered as the next message of this process.
        """
        message = CounterReading(
            position=StreamPosition(origin=self.origin), reading=reading
        )
        self.assign_next_sequence_number(message=message)
        return message


@dataclass(kw_only=True)
class CounterCopy(ReceivingParticipant):
    """
    The copy one process keeps of a counter, showing the readings the copies of the same
    counter in other processes publish.
    """

    sender: Sender
    """
    The process this copy is in.
    """

    counter_id: UUID = field(default_factory=uuid4)
    """
    The id of the counter, which every copy of it shares.
    """

    reading: int = 0
    """
    The value this copy shows.
    """

    @property
    def origin(self) -> MessageOrigin:
        return MessageOrigin(sender=self.sender, model_id=self.counter_id)

    def receive(self, *, received: ReceivedMessage) -> None:
        reading = from_json(received.content)
        self.reading = reading.reading
        self.record_applied(position=reading.position)


@dataclass(kw_only=True)
class CounterCopyRefusingEveryReading(CounterCopy):
    """
    A copy of a counter that can apply none of the readings it receives.
    """

    def receive(self, *, received: ReceivedMessage) -> None:
        raise ReadingRefusedError()
