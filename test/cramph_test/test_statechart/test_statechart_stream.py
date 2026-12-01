"""
Tests that a statechart publishes the change blocks it made and the states of its nodes
as a stream of updates, and that a copy following that stream holds the same structure
and states.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from cramph.composites import (
    ChildChooserAccess,
    CompositeNodeChoosingItsChild,
    Sequence,
)
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from cramph.monitors import CountTicks
from cramph.nodes_for_testing import ConstTrueNode
from cramph.statechart import Statechart
from cramph.statechart_stream import StatechartFollower
from krrood_synchronization.messages import ReceivedMessage, Sender
from semantic_digital_twin.world import World

from ..dataset.statechart_stream_mimics import (
    ParticipantOfAnotherStream,
    StatechartPublisherIntoList,
)
from .test_composite_node_choosing_its_child import ChooserAnsweringInTurn
from .test_statechart_changes import (
    empty_statechart,
    node_arriving_at_once,
    replay,
    statechart_with_a_sequence_and_nested_composites,
    structure,
)

# %% helpers


def copy_from_document(*, statechart: Statechart) -> Statechart:
    """
    :return: The structure copy of `statechart` a process builds from its document, as
        a goal hands it over, after a trip through a JSON string.
    """
    return Statechart.from_json(
        data=json.loads(json.dumps(statechart.create_structure_copy().to_json())),
        context=StatechartContext(world=World()),
    )


def deliver(
    *, publisher: StatechartPublisherIntoList, follower: StatechartFollower
) -> None:
    """
    Hand every update `publisher` published since the last delivery to `follower`.
    """
    for content in publisher.take_published():
        follower.receive(received=ReceivedMessage.from_json(content=content))


def publisher_of(
    *,
    statechart: Statechart,
    required_participants: list[ParticipantOfAnotherStream] | None = None,
) -> StatechartPublisherIntoList:
    """
    :return: A publisher of the changes `statechart` makes from now on.
    """
    return StatechartPublisherIntoList(
        sender=Sender(node_name="server", process_id=1),
        statechart=statechart,
        required_participants=required_participants or [],
    )


@dataclass(kw_only=True)
class FollowedRun:
    """
    A statechart that runs and publishes its changes, and a copy that follows them.
    """

    statechart: Statechart
    """
    The statechart that runs.
    """

    executor: StatechartExecutor
    """
    Ticks :attr:`statechart`.
    """

    publisher: StatechartPublisherIntoList
    """
    Publishes the changes of :attr:`statechart`.
    """

    follower: StatechartFollower
    """
    Follows the changes into a copy of :attr:`statechart` built from its document.
    """


@pytest.fixture
def followed_run(statechart_context: StatechartContext) -> FollowedRun:
    """
    A node that chooses its child once a delay ended, in a statechart handed over as a
    document before it compiled.
    """
    statechart_context.add_extension(
        extension=ChildChooserAccess(
            choosers=[ChooserAnsweringInTurn(children=[ConstTrueNode(name="chosen")])]
        )
    )
    statechart = Statechart(context=statechart_context)
    statechart.add_node(
        node=Sequence(
            nodes=[
                CountTicks(name="delay", ticks=2),
                CompositeNodeChoosingItsChild(name="statement"),
            ]
        )
    )
    follower = StatechartFollower(statechart=copy_from_document(statechart=statechart))
    publisher = publisher_of(statechart=statechart)
    executor = StatechartExecutor(context=statechart_context, extensions=[publisher])
    executor.compile(statechart=statechart)
    return FollowedRun(
        statechart=statechart, executor=executor, publisher=publisher, follower=follower
    )


# %% the id of a statechart


def test_every_statechart_has_an_id_of_its_own() -> None:
    assert empty_statechart().statechart_id != empty_statechart().statechart_id


def test_the_document_of_a_statechart_keeps_its_id() -> None:
    statechart = statechart_with_a_sequence_and_nested_composites()

    assert (
        copy_from_document(statechart=statechart).statechart_id
        == statechart.statechart_id
    )


def test_a_structure_copy_keeps_the_id() -> None:
    statechart = statechart_with_a_sequence_and_nested_composites()

    assert statechart.create_structure_copy().statechart_id == statechart.statechart_id


# %% blocks made and blocks received


def test_a_block_a_statechart_made_was_not_received() -> None:
    statechart = statechart_with_a_sequence_and_nested_composites()

    assert [
        block.was_received
        for block in statechart.structure_change_recorder.change_blocks
    ] == [False] * len(statechart.structure_change_recorder.change_blocks)


def test_a_block_applied_from_another_statechart_was_received() -> None:
    sender = statechart_with_a_sequence_and_nested_composites()

    receiver = replay(
        blocks=sender.structure_change_recorder.change_blocks,
        receiver=empty_statechart(),
    )

    assert [
        block.was_received for block in receiver.structure_change_recorder.change_blocks
    ] == [True] * len(receiver.structure_change_recorder.change_blocks)


# %% publishing


def test_the_updates_name_the_statechart_as_their_model(
    followed_run: FollowedRun,
) -> None:
    followed_run.executor.tick()

    assert {
        ReceivedMessage.from_json(content=content).position.origin.model_id
        for content in followed_run.publisher.take_published()
    } == {followed_run.statechart.statechart_id}


def test_a_statechart_whose_states_did_not_change_publishes_nothing(
    followed_run: FollowedRun,
) -> None:
    followed_run.executor.tick()
    followed_run.publisher.take_published()

    followed_run.publisher.after_tick(executor=followed_run.executor)

    assert followed_run.publisher.take_published() == []


def test_a_received_block_is_not_published() -> None:
    """
    Its maker publishes it, so publishing it again would send it back.
    """
    sender = statechart_with_a_sequence_and_nested_composites()
    receiver = empty_statechart()
    publisher = publisher_of(statechart=receiver)
    replay(blocks=sender.structure_change_recorder.change_blocks, receiver=receiver)

    updates = publisher.take_unpublished_updates(tick_count=0)

    assert [update.change_block for update in updates] == [None] * len(updates)


def test_the_updates_require_what_the_other_streams_of_the_process_contain() -> None:
    """
    A change block may refer to what another stream changed, such as a body the world of
    the process added.
    """
    world = ParticipantOfAnotherStream(node_name="world")
    world_change = world.publish_change()
    statechart = empty_statechart()
    publisher = publisher_of(statechart=statechart, required_participants=[world])
    statechart.add_node(node=node_arriving_at_once(name="added"))

    updates = publisher.take_unpublished_updates(tick_count=0)

    assert [update.required_positions for update in updates] == [[world_change]] * (
        len(updates)
    )


# %% following


def test_a_follower_holds_the_structure_and_the_states_of_the_running_statechart(
    followed_run: FollowedRun,
) -> None:
    """
    The child joined after the document was handed over, and its states follow.
    """
    for _ in range(4):
        followed_run.executor.tick()

    deliver(publisher=followed_run.publisher, follower=followed_run.follower)

    assert structure(statechart=followed_run.follower.statechart) == structure(
        statechart=followed_run.statechart
    )
    assert (
        followed_run.follower.statechart.life_cycle_state
        == followed_run.statechart.life_cycle_state
    )


def test_a_follower_applies_an_update_once(followed_run: FollowedRun) -> None:
    """
    A follower subscribed twice receives every update twice.
    """
    for _ in range(4):
        followed_run.executor.tick()
    published = followed_run.publisher.take_published()

    for content in [*published, *published]:
        followed_run.follower.receive(
            received=ReceivedMessage.from_json(content=content)
        )

    assert structure(statechart=followed_run.follower.statechart) == structure(
        statechart=followed_run.statechart
    )


def test_a_follower_ignores_the_updates_of_another_statechart(
    followed_run: FollowedRun,
) -> None:
    other_statechart = statechart_with_a_sequence_and_nested_composites()
    other_publisher = publisher_of(statechart=other_statechart)
    structure_before = structure(statechart=followed_run.follower.statechart)
    other_statechart.add_node(node=node_arriving_at_once(name="added"))
    other_publisher.publish_changes(tick_count=0)

    deliver(publisher=other_publisher, follower=followed_run.follower)

    assert structure(statechart=followed_run.follower.statechart) == structure_before


def test_a_follower_holds_an_update_back_until_its_process_caught_up(
    statechart_context: StatechartContext,
) -> None:
    """
    The update may refer to what the other stream changed, such as a body the world of
    the publishing process added, which the following process has to hold first.
    """
    server_world = ParticipantOfAnotherStream(node_name="server_world")
    client_world = ParticipantOfAnotherStream(node_name="client_world")
    statechart = Statechart(context=statechart_context)
    follower = StatechartFollower(
        statechart=copy_from_document(statechart=statechart),
        required_participants=[client_world],
    )
    publisher = publisher_of(
        statechart=statechart, required_participants=[server_world]
    )
    world_change = server_world.publish_change()
    statechart.add_node(node=node_arriving_at_once(name="added"))
    publisher.publish_changes(tick_count=0)
    deliver(publisher=publisher, follower=follower)
    structure_while_held_back = structure(statechart=follower.statechart)

    client_world.record_applied(position=world_change)
    follower.apply_ready_messages()

    assert structure_while_held_back == []
    assert structure(statechart=follower.statechart) == structure(statechart=statechart)
