"""
Tests that a message names the positions of other streams it builds on, that a process
knows which positions it caught up with, and that a message is held back until its
process caught up with what it builds on.
"""

from __future__ import annotations

import json

import pytest

from krrood.adapters.json_serializer import to_json
from krrood_synchronization.messages import (
    MessageOrigin,
    ReceivedMessage,
    Sender,
    StreamPosition,
)
from krrood_synchronization.stream_participants import HeldBackMessages

from .dataset.counter_peers import CounterPeer, CounterReading

# %% fixtures and helpers


@pytest.fixture
def other_stream() -> CounterPeer:
    """
    A publisher of another stream that the readings of :func:`sender` build on.
    """
    return CounterPeer(
        own_origin=MessageOrigin(sender=Sender(node_name="other", process_id=3))
    )


def received(*, reading: CounterReading) -> ReceivedMessage:
    """
    :return: `reading` as a receiver gets it, after a trip through a JSON string.
    """
    return ReceivedMessage.from_json(content=json.loads(json.dumps(to_json(reading))))


def reading_building_on(
    *, sender: CounterPeer, required: CounterReading
) -> CounterReading:
    """
    :return: The next reading of `sender`, which requires `required` to be applied.
    """
    reading = sender.read_counter(reading=1)
    reading.required_positions = [required.position]
    return reading


def release_every_ready_message(
    *, held_back: HeldBackMessages
) -> list[ReceivedMessage]:
    """
    :return: The messages `held_back` releases now, in the order it releases them.
    """
    released = []
    while (message := held_back.release_next_ready_message()) is not None:
        released.append(message)
    return released


# %% naming the required positions


def test_a_message_requires_nothing_at_first(sender: CounterPeer) -> None:
    assert sender.read_counter(reading=1).required_positions == []


def test_the_required_positions_reach_the_receiver(
    sender: CounterPeer, other_stream: CounterPeer
) -> None:
    reading = reading_building_on(
        sender=sender, required=other_stream.read_counter(reading=1)
    )

    assert received(reading=reading).required_positions == reading.required_positions


# %% catching up


def test_a_participant_caught_up_with_what_it_published(sender: CounterPeer) -> None:
    reading = sender.read_counter(reading=1)

    assert sender.has_caught_up_with(position=reading.position)


def test_a_participant_did_not_catch_up_with_what_it_did_not_publish_yet(
    sender: CounterPeer,
) -> None:
    sender.read_counter(reading=1)
    next_position = StreamPosition(
        origin=sender.origin, sequence_number=sender.published_sequence_number + 1
    )

    assert not sender.has_caught_up_with(position=next_position)


def test_a_participant_caught_up_with_what_it_applied(
    sender: CounterPeer, receiver: CounterPeer
) -> None:
    reading = sender.read_counter(reading=1)

    receiver.record_applied(position=reading.position)

    assert receiver.has_caught_up_with(position=reading.position)


def test_a_participant_did_not_catch_up_with_what_it_only_received(
    sender: CounterPeer, receiver: CounterPeer
) -> None:
    reading = sender.read_counter(reading=1)

    receiver.record_received(position=reading.position)

    assert not receiver.has_caught_up_with(position=reading.position)


def test_the_contained_positions_name_the_applied_and_the_own_publications(
    sender: CounterPeer, receiver: CounterPeer
) -> None:
    applied = sender.read_counter(reading=1)
    receiver.record_applied(position=applied.position)
    published = receiver.read_counter(reading=2)

    assert receiver.contained_positions == [applied.position, published.position]


# %% holding messages back


def test_a_message_requiring_nothing_is_released_at_once(
    sender: CounterPeer, receiver: CounterPeer
) -> None:
    held_back = HeldBackMessages(participants=[receiver])
    message = received(reading=sender.read_counter(reading=1))

    held_back.hold(received=message)

    assert release_every_ready_message(held_back=held_back) == [message]


def test_a_message_is_held_back_until_what_it_requires_was_applied(
    sender: CounterPeer, receiver: CounterPeer, other_stream: CounterPeer
) -> None:
    required = other_stream.read_counter(reading=1)
    held_back = HeldBackMessages(participants=[receiver])
    message = received(reading=reading_building_on(sender=sender, required=required))
    held_back.hold(received=message)

    released_before = release_every_ready_message(held_back=held_back)
    receiver.record_applied(position=required.position)

    assert released_before == []
    assert release_every_ready_message(held_back=held_back) == [message]


def test_a_message_behind_a_held_back_one_waits_for_it(
    sender: CounterPeer, receiver: CounterPeer, other_stream: CounterPeer
) -> None:
    """
    The messages of a stream are applied in the order they were published.
    """
    required = other_stream.read_counter(reading=1)
    held_back = HeldBackMessages(participants=[receiver])
    first = received(reading=reading_building_on(sender=sender, required=required))
    second = received(reading=sender.read_counter(reading=2))
    held_back.hold(received=first)
    held_back.hold(received=second)

    released_before = release_every_ready_message(held_back=held_back)
    receiver.record_applied(position=required.position)

    assert released_before == []
    assert release_every_ready_message(held_back=held_back) == [first, second]


def test_a_released_message_is_not_released_again(
    sender: CounterPeer, receiver: CounterPeer
) -> None:
    held_back = HeldBackMessages(participants=[receiver])
    held_back.hold(received=received(reading=sender.read_counter(reading=1)))
    release_every_ready_message(held_back=held_back)

    assert release_every_ready_message(held_back=held_back) == []


def test_any_participant_may_have_caught_up_with_a_required_position(
    sender: CounterPeer, receiver: CounterPeer, other_stream: CounterPeer
) -> None:
    """
    Each participant of a process follows streams of its own, such as those of a world
    and those of a statechart.
    """
    required = other_stream.read_counter(reading=1)
    held_back = HeldBackMessages(participants=[receiver, other_stream])
    message = received(reading=reading_building_on(sender=sender, required=required))

    held_back.hold(received=message)

    assert release_every_ready_message(held_back=held_back) == [message]


# %% processes keeping only some of the models


def test_a_message_does_not_wait_for_a_model_no_participant_keeps_if_told_not_to(
    sender: CounterPeer, receiver: CounterPeer, other_stream: CounterPeer
) -> None:
    """
    A process that observes a model without the models it builds on never catches up
    with their positions.
    """
    required = other_stream.read_counter(reading=1)
    held_back = HeldBackMessages(participants=[receiver], waits_for_unkept_models=False)
    message = received(reading=reading_building_on(sender=sender, required=required))

    held_back.hold(received=message)

    assert release_every_ready_message(held_back=held_back) == [message]


def test_a_message_still_waits_for_a_model_a_participant_keeps(
    sender: CounterPeer, receiver: CounterPeer
) -> None:
    copy_elsewhere = CounterPeer(
        own_origin=MessageOrigin(
            sender=Sender(node_name="elsewhere", process_id=4),
            model_id=receiver.origin.model_id,
        )
    )
    required = copy_elsewhere.read_counter(reading=1)
    held_back = HeldBackMessages(participants=[receiver], waits_for_unkept_models=False)
    message = received(reading=reading_building_on(sender=sender, required=required))
    held_back.hold(received=message)

    released_before = release_every_ready_message(held_back=held_back)
    receiver.record_applied(position=required.position)

    assert released_before == []
    assert release_every_ready_message(held_back=held_back) == [message]
