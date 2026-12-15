"""
Tests that synchronizers on one ROS topic apply each other's messages, ignore their own,
warn about lost messages, remember the messages they could not apply, and wait for the
topic to reach its subscribers before they publish.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import timedelta
from uuid import uuid4

import pytest
import std_msgs.msg
from rclpy.node import Node
from typing_extensions import Any, Callable, Iterator

from krrood.adapters.json_serializer import to_json
from krrood.patterns.called_positionally import called_positionally
from krrood_synchronization.messages import (
    MessageOrigin,
    ReceivedMessage,
    Sender,
    StreamPosition,
)
from krrood_synchronization.ros.exceptions import SynchronizerNotConnectedError

from .dataset.counter_on_topic import CounterOnTopic
from .dataset.counter_peers import CounterReading

# %% helpers


def unique_topic(*, scenario: str) -> str:
    """
    :param scenario: Says which scenario the topic belongs to.
    :return: A topic that no other test and no other process publishes on, since
        synchronizers of other processes on the same ROS domain would be heard.
    """
    return f"/{scenario}_{uuid4().hex}"


def wait_until(
    *,
    condition: Callable[[], bool],
    timeout: timedelta = timedelta(seconds=5),
    poll_interval: timedelta = timedelta(seconds=0.05),
) -> bool:
    """
    :param condition: Holds once the awaited state is reached.
    :param timeout: How long to wait at most.
    :param poll_interval: The time between two looks at `condition`.
    :return: Whether `condition` held before `timeout` passed.
    """
    deadline = time.monotonic() + timeout.total_seconds()
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(poll_interval.total_seconds())
    return condition()


def serialized(*, reading: CounterReading) -> std_msgs.msg.String:
    """
    :return: `reading` as it travels on a topic.
    """
    return std_msgs.msg.String(data=json.dumps(to_json(reading)))


def reading_of(
    *, publisher: MessageOrigin, sequence_number: int, value: int
) -> CounterReading:
    """
    :return: The reading `value`, published by `publisher` at `sequence_number`.
    """
    return CounterReading(
        position=StreamPosition(origin=publisher, sequence_number=sequence_number),
        reading=value,
    )


@dataclass(kw_only=True)
class RecordingLogger:
    """
    Stands in for the logger of a ROS node, recording what it is given.
    """

    warnings: list[str] = field(default_factory=list)
    """
    Every warning given, in order.
    """

    errors: list[str] = field(default_factory=list)
    """
    Every error given, in order.
    """

    @called_positionally
    def warning(self, message: str, **kwargs: Any) -> None:
        self.warnings.append(message)

    @called_positionally
    def error(self, message: str, **kwargs: Any) -> None:
        self.errors.append(message)


@dataclass(kw_only=True)
class PublisherWithAppearingSubscribers:
    """
    Stands in for a publisher whose subscribers turn up one after the other.

    Whether a synchronizer may publish depends on subscribers that ROS discovers over
    time, and a test can only exercise the waiting for them by deciding when they
    appear.
    """

    subscriber_counts: list[int]
    """
    What each look at the topic reports, the last entry from then on.
    """

    looks: int = field(default=0, init=False)
    """
    How often the subscribers were counted.
    """

    def get_subscription_count(self) -> int:
        count = self.subscriber_counts[min(self.looks, len(self.subscriber_counts) - 1)]
        self.looks += 1
        return count


def connect_with_appearing_subscribers(
    *, counter: CounterOnTopic, subscriber_counts: list[int]
) -> timedelta:
    """
    Let `counter` connect against subscribers that appear as given.

    :param counter: The synchronizer whose connecting is exercised.
    :param subscriber_counts: What each look at the topic reports.
    :return: The time spent connecting.
    """
    ros_publisher = counter.publisher
    counter.publisher = PublisherWithAppearingSubscribers(
        subscriber_counts=subscriber_counts
    )
    started_at = time.monotonic()
    try:
        counter.wait_until_connected()
        return timedelta(seconds=time.monotonic() - started_at)
    finally:
        counter.publisher = ros_publisher


# %% fixtures


@pytest.fixture
def stranger() -> MessageOrigin:
    """
    A publisher in another process.
    """
    return MessageOrigin(sender=Sender(node_name="stranger", process_id=0))


@pytest.fixture
def counter(rclpy_node: Node) -> Iterator[CounterOnTopic]:
    """
    A counter on a topic of its own.
    """
    counter = CounterOnTopic(
        node=rclpy_node, topic_name=unique_topic(scenario="counter")
    )
    yield counter
    counter.close()


@pytest.fixture
def logger(rclpy_node: Node, monkeypatch: pytest.MonkeyPatch) -> RecordingLogger:
    """
    Records what the synchronizers of `rclpy_node` log.
    """
    logger = RecordingLogger()
    monkeypatch.setattr(rclpy_node, "get_logger", lambda: logger)
    return logger


# %% delivery


def test_a_reading_reaches_the_other_counter_on_the_topic(rclpy_node: Node) -> None:
    topic = unique_topic(scenario="delivery")
    showing = CounterOnTopic(node=rclpy_node, topic_name=topic)
    following = CounterOnTopic(node=rclpy_node, topic_name=topic)
    try:
        showing.show(reading=5)

        assert wait_until(
            condition=lambda: following.has_applied(
                position=showing.latest_published_position
            )
        )
        assert following.reading == 5
    finally:
        showing.close()
        following.close()


def test_a_counter_ignores_its_own_readings(counter: CounterOnTopic) -> None:
    counter.subscription_callback(
        serialized(
            reading=reading_of(publisher=counter.origin, sequence_number=1, value=5)
        )
    )

    assert counter.reading == 0


def test_a_counter_drops_its_own_reading_before_reading_its_position(
    counter: CounterOnTopic, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Every message a synchronizer publishes comes back to it, so building the echo's
    position costs a receiver of a busy stream as much as a real message.
    """
    built_positions = []
    monkeypatch.setattr(
        ReceivedMessage,
        "from_json",
        classmethod(lambda cls, *, content: built_positions.append(content)),
    )

    counter.subscription_callback(
        serialized(
            reading=reading_of(publisher=counter.origin, sequence_number=1, value=5)
        )
    )

    assert built_positions == []


def test_a_counter_applies_a_reading_of_another_model_from_its_own_node(
    counter: CounterOnTopic,
) -> None:
    neighbour = MessageOrigin(sender=counter.origin.sender, model_id=uuid4())

    counter.subscription_callback(
        serialized(reading=reading_of(publisher=neighbour, sequence_number=1, value=5))
    )

    assert counter.reading == 5


def test_a_reading_already_applied_is_not_applied_again(
    counter: CounterOnTopic, stranger: MessageOrigin
) -> None:
    counter.subscription_callback(
        serialized(reading=reading_of(publisher=stranger, sequence_number=1, value=3))
    )
    counter.subscription_callback(
        serialized(reading=reading_of(publisher=stranger, sequence_number=1, value=9))
    )

    assert counter.reading == 3


# %% lost messages


def test_a_receiver_that_lost_messages_warns_about_it(
    counter: CounterOnTopic, logger: RecordingLogger, stranger: MessageOrigin
) -> None:
    """
    Its copy may differ from the publisher's in what the lost messages carried.
    """
    for sequence_number in (1, 4):
        counter.subscription_callback(
            serialized(
                reading=reading_of(
                    publisher=stranger, sequence_number=sequence_number, value=1
                )
            )
        )

    assert len(logger.warnings) == 1


def test_messages_received_in_sequence_are_not_lost(
    counter: CounterOnTopic, logger: RecordingLogger, stranger: MessageOrigin
) -> None:
    for sequence_number in (1, 2):
        counter.subscription_callback(
            serialized(
                reading=reading_of(
                    publisher=stranger, sequence_number=sequence_number, value=1
                )
            )
        )

    assert logger.warnings == []


def test_a_publisher_heard_from_for_the_first_time_has_lost_nothing(
    counter: CounterOnTopic, logger: RecordingLogger, stranger: MessageOrigin
) -> None:
    """
    A receiver that joins late starts somewhere in the middle of the stream, having
    fetched what was published before.
    """
    counter.subscription_callback(
        serialized(reading=reading_of(publisher=stranger, sequence_number=7, value=1))
    )

    assert logger.warnings == []


# %% messages that cannot be applied


def test_a_message_that_cannot_be_applied_is_remembered(
    counter: CounterOnTopic, logger: RecordingLogger, stranger: MessageOrigin
) -> None:
    negative = reading_of(publisher=stranger, sequence_number=1, value=-1)

    counter.subscription_callback(serialized(reading=negative))

    assert counter.divergence_from(publisher=stranger).position == negative.position


def test_a_message_that_cannot_be_applied_is_logged(
    counter: CounterOnTopic, logger: RecordingLogger, stranger: MessageOrigin
) -> None:
    counter.subscription_callback(
        serialized(reading=reading_of(publisher=stranger, sequence_number=1, value=-1))
    )

    assert len(logger.errors) == 1


def test_a_counter_keeps_applying_after_a_message_it_cannot_apply(
    counter: CounterOnTopic, logger: RecordingLogger, stranger: MessageOrigin
) -> None:
    for sequence_number, value in ((1, -1), (2, 7)):
        counter.subscription_callback(
            serialized(
                reading=reading_of(
                    publisher=stranger, sequence_number=sequence_number, value=value
                )
            )
        )

    assert counter.reading == 7


def test_a_programming_error_while_applying_is_raised(
    counter: CounterOnTopic, stranger: MessageOrigin, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    An error that is not a :class:`~krrood.exceptions.DataclassException` is a
    programming error, so it is raised instead of logged.
    """

    def fail_like_a_bug(**kwargs: Any) -> None:
        """
        Fail as a programming error would, not as a message that cannot be applied.
        """
        raise KeyError(kwargs)

    monkeypatch.setattr(counter, "_handle_received_message", fail_like_a_bug)

    with pytest.raises(KeyError):
        counter.subscription_callback(
            serialized(
                reading=reading_of(publisher=stranger, sequence_number=1, value=1)
            )
        )


# %% connecting


def test_a_synchronizer_waits_until_no_further_subscriber_appears(
    rclpy_node: Node,
) -> None:
    """
    Subscribers of a topic are discovered one after the other, so a synchronizer that
    stopped waiting at the first one would still publish where the others cannot hear
    it.
    """
    counter = CounterOnTopic(
        node=rclpy_node,
        topic_name=unique_topic(scenario="waits_for_subscribers"),
        discovery_settle_time=timedelta(seconds=0.3),
    )
    try:
        spent_connecting = connect_with_appearing_subscribers(
            counter=counter, subscriber_counts=[1, 2]
        )

        assert spent_connecting >= counter.discovery_settle_time
    finally:
        counter.close()


def test_a_synchronizer_that_reaches_no_subscriber_at_all_says_so(
    rclpy_node: Node,
) -> None:
    """
    A topic that not even the subscriber of this synchronizer reaches carries nothing,
    and silently publishing into it would hide that.
    """
    counter = CounterOnTopic(
        node=rclpy_node,
        topic_name=unique_topic(scenario="reaches_no_subscriber"),
        connection_timeout=timedelta(seconds=0.3),
    )
    try:
        with pytest.raises(SynchronizerNotConnectedError) as raised:
            connect_with_appearing_subscribers(counter=counter, subscriber_counts=[0])

        assert raised.value.topic_name == counter.topic_name
        assert raised.value.timeout == counter.connection_timeout
    finally:
        counter.close()
