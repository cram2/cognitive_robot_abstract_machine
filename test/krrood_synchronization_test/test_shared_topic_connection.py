"""
Tests that a topic connection shared by the participants of a process hands each message
to the participant keeping a copy of the model the message names.
"""

from __future__ import annotations

import json

import pytest
import std_msgs.msg
from rclpy.node import Node
from typing_extensions import Iterator

from krrood.adapters.json_serializer import to_json
from krrood_synchronization.messages import MessageOrigin, Sender, StreamPosition
from krrood_synchronization.ros.topic_connection import SharedTopicConnection

from .dataset.counter_peers import CounterCopy, CounterReading
from .test_topic_synchronizer import unique_topic

# %% helpers


def arriving(
    *,
    connection: SharedTopicConnection,
    publisher: MessageOrigin,
    value: int,
    sequence_number: int = 1,
) -> None:
    """
    Let the reading of `publisher` numbered `sequence_number`, showing `value`, arrive
    at `connection`.
    """
    reading = CounterReading(
        position=StreamPosition(origin=publisher, sequence_number=sequence_number),
        reading=value,
    )
    connection.subscription_callback(
        std_msgs.msg.String(data=json.dumps(to_json(reading)))
    )


def origin_of_copy_in_another_process(*, copy: CounterCopy) -> MessageOrigin:
    """
    :return: The origin of the copy of the same counter in another process.
    """
    return MessageOrigin(
        sender=Sender(node_name="elsewhere", process_id=0), model_id=copy.counter_id
    )


# %% fixtures


@pytest.fixture
def connection(rclpy_node: Node) -> Iterator[SharedTopicConnection]:
    """
    A connection to a topic of its own.
    """
    connection = SharedTopicConnection(
        node=rclpy_node, topic_name=unique_topic(scenario="shared")
    )
    yield connection
    connection.close()


@pytest.fixture
def copy() -> CounterCopy:
    """
    A copy of a counter in this process.
    """
    return CounterCopy(sender=Sender(node_name="here", process_id=1))


# %% handing messages out


def test_a_message_reaches_the_copy_of_the_model_it_names(
    connection: SharedTopicConnection, copy: CounterCopy
) -> None:
    other_copy = CounterCopy(sender=copy.sender)
    connection.follow(participant=copy)
    connection.follow(participant=other_copy)

    arriving(
        connection=connection,
        publisher=origin_of_copy_in_another_process(copy=copy),
        value=5,
    )

    assert (copy.reading, other_copy.reading) == (5, 0)


def test_a_message_of_a_model_no_copy_follows_is_ignored(
    connection: SharedTopicConnection, copy: CounterCopy
) -> None:
    arriving(
        connection=connection,
        publisher=origin_of_copy_in_another_process(copy=copy),
        value=5,
    )

    assert copy.reading == 0


def test_a_copy_does_not_receive_its_own_messages(
    connection: SharedTopicConnection, copy: CounterCopy
) -> None:
    connection.follow(participant=copy)

    arriving(connection=connection, publisher=copy.origin, value=5)

    assert copy.reading == 0


def test_a_copy_that_follows_another_model_no_longer_receives_the_first(
    connection: SharedTopicConnection, copy: CounterCopy
) -> None:
    connection.follow(participant=copy)
    first_model = origin_of_copy_in_another_process(copy=copy)
    copy.counter_id = CounterCopy(sender=copy.sender).counter_id
    connection.follow(participant=copy)

    arriving(connection=connection, publisher=first_model, value=5)

    assert copy.reading == 0


# %% keeping the messages of a model until a copy follows it


def test_the_messages_of_a_model_are_no_longer_kept_once_keeping_them_stopped(
    connection: SharedTopicConnection, copy: CounterCopy
) -> None:
    publisher = origin_of_copy_in_another_process(copy=copy)
    connection.start_keeping_messages(model_id=copy.counter_id)
    arriving(connection=connection, publisher=publisher, value=5)
    connection.stop_keeping_messages(model_id=copy.counter_id)
    arriving(connection=connection, publisher=publisher, value=7, sequence_number=2)

    connection.follow(participant=copy)

    assert copy.reading == 0


def test_closing_the_connection_lets_go_of_the_messages_it_kept(
    connection: SharedTopicConnection, copy: CounterCopy
) -> None:
    connection.start_keeping_messages(model_id=copy.counter_id)
    arriving(
        connection=connection,
        publisher=origin_of_copy_in_another_process(copy=copy),
        value=5,
    )

    connection.close()
    connection.follow(participant=copy)

    assert copy.reading == 0


def test_the_kept_messages_of_a_model_reach_the_copy_that_follows_it_in_order(
    connection: SharedTopicConnection, copy: CounterCopy
) -> None:
    publisher = origin_of_copy_in_another_process(copy=copy)
    connection.start_keeping_messages(model_id=copy.counter_id)
    arriving(connection=connection, publisher=publisher, value=5, sequence_number=1)
    arriving(connection=connection, publisher=publisher, value=7, sequence_number=2)

    connection.follow(participant=copy)

    assert copy.reading == 7
    assert copy.has_caught_up_with(
        position=StreamPosition(origin=publisher, sequence_number=2)
    )


def test_the_messages_of_a_model_nobody_asked_to_keep_are_not_kept(
    connection: SharedTopicConnection, copy: CounterCopy
) -> None:
    arriving(
        connection=connection,
        publisher=origin_of_copy_in_another_process(copy=copy),
        value=5,
    )

    connection.follow(participant=copy)

    assert copy.reading == 0


def test_the_messages_of_a_followed_model_are_no_longer_kept(
    connection: SharedTopicConnection, copy: CounterCopy
) -> None:
    publisher = origin_of_copy_in_another_process(copy=copy)
    connection.start_keeping_messages(model_id=copy.counter_id)
    connection.follow(participant=copy)
    arriving(connection=connection, publisher=publisher, value=5, sequence_number=1)
    later_copy = CounterCopy(sender=copy.sender, counter_id=copy.counter_id)

    connection.follow(participant=later_copy)

    assert (copy.reading, later_copy.reading) == (5, 0)
