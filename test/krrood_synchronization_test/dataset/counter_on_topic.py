"""
A counter whose readings are kept in step with other counters over a ROS topic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID, uuid4

from krrood.adapters.json_serializer import from_json
from krrood.exceptions import DataclassException
from krrood_synchronization.messages import ReceivedMessage, StreamPosition
from krrood_synchronization.ros.topic_synchronizer import TopicSynchronizer

from .counter_peers import CounterReading

# %% readings a counter cannot show


@dataclass(kw_only=True)
class NegativeReadingError(DataclassException):
    """
    Raised for a reading below zero, which no counter shows.
    """

    reading: CounterReading
    """
    The reading that was received.
    """

    def error_message(self) -> str:
        return f"A counter cannot show {self.reading.reading}."

    def suggest_correction(self) -> str:
        return "Publish only readings of zero or more."


# %% the counter


@dataclass(kw_only=True)
class CounterOnTopic(TopicSynchronizer):
    """
    A counter that publishes what it shows on a topic and shows what the other counters
    on that topic publish.
    """

    counter_id: UUID = field(default_factory=uuid4)
    """
    The id of this counter, which no other counter has.
    """

    reading: int = 0
    """
    The value the counter shows.
    """

    @property
    def model_id(self) -> UUID:
        return self.counter_id

    def show(self, *, reading: int) -> None:
        """
        Show `reading` and publish it to the other counters.
        """
        self.reading = reading
        self.publish(
            message=CounterReading(
                position=StreamPosition(origin=self.origin), reading=reading
            )
        )

    def _handle_received_message(self, *, received: ReceivedMessage) -> None:
        reading = from_json(received.content)
        if reading.reading < 0:
            raise NegativeReadingError(reading=reading)
        self.reading = reading.reading
        self.record_applied(position=reading.position)
