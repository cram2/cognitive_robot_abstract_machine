"""
Tests that a copy of a statechart publishes the change blocks it made and the states of
its nodes as a stream of updates, and that another copy applying that stream holds the
same structure and states.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, replace
from datetime import timedelta

import pytest

from cramph.composites import (
    ChildChooserAccess,
    CompositeNodeChoosingItsChild,
    Sequence,
)
from cramph.context import StatechartContext
from cramph.data_types import Framework, ObservationStateValue
from cramph.executor import Executor, StatechartExecutor
from cramph.monitors import CountTicks
from cramph.node import ReadingFramework
from cramph.nodes_for_testing import ConstTrueNode, NodeSucceedingOnObservingTrue
from cramph.reported_statechart import ReportedNodeStates
from cramph.statechart import Statechart
from cramph.statechart_stream import StatechartSynchronizer
from krrood_synchronization.messages import ReceivedMessage, Sender, StreamPosition
from semantic_digital_twin.world import World

from ..dataset.statechart_stream_mimics import (
    ParticipantOfAnotherStream,
    StatechartIdReplacingTheStatechart,
    TickedSynchronizerPublishingIntoList,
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
    *,
    publisher: TickedSynchronizerPublishingIntoList,
    receiver: StatechartSynchronizer,
) -> None:
    """
    Hand every update `publisher` published since the last delivery to `receiver`,
    recording its arrival as the topic does.
    """
    for content in publisher.take_published():
        received = ReceivedMessage.from_json(content=content)
        receiver.record_received(position=received.position)
        receiver.receive(received=received)


def unstarted_synchronizer(*, node_name: str) -> StatechartSynchronizer:
    """
    :return: A synchronizer of the process `node_name` that keeps no statechart in step
        yet.
    """
    return StatechartSynchronizer(sender=Sender(node_name=node_name, process_id=1))


def unstarted_ticked_synchronizer(
    *, node_name: str
) -> TickedSynchronizerPublishingIntoList:
    """
    :return: A synchronizer of the process `node_name` for the copy an executor ticks,
        which keeps no statechart in step yet.
    """
    return TickedSynchronizerPublishingIntoList(
        sender=Sender(node_name=node_name, process_id=1)
    )


def synchronizer_of(
    *,
    statechart: Statechart,
    node_name: str = "server",
    required_participants: list[ParticipantOfAnotherStream] | None = None,
) -> StatechartSynchronizer:
    """
    :return: A synchronizer keeping `statechart` in step from now on, in the process
        `node_name`, as a copy no executor ticks.
    """
    synchronizer = StatechartSynchronizer(
        sender=Sender(node_name=node_name, process_id=1),
        required_participants=required_participants or [],
    )
    synchronizer.start_synchronizing(statechart=statechart)
    return synchronizer


def ticked_synchronizer_of(
    *,
    statechart: Statechart,
    node_name: str = "server",
    required_participants: list[ParticipantOfAnotherStream] | None = None,
) -> TickedSynchronizerPublishingIntoList:
    """
    :return: A synchronizer keeping `statechart` in step from now on, in the process
        `node_name`, as the copy an executor ticks.
    """
    synchronizer = TickedSynchronizerPublishingIntoList(
        sender=Sender(node_name=node_name, process_id=1),
        required_participants=required_participants or [],
    )
    synchronizer.start_synchronizing(statechart=statechart)
    return synchronizer


@dataclass(kw_only=True)
class FollowedRun:
    """
    A statechart that runs and publishes its changes, and a copy that applies them.
    """

    statechart: Statechart
    """
    The statechart that runs.
    """

    executor: StatechartExecutor
    """
    Ticks :attr:`statechart`.
    """

    publisher: TickedSynchronizerPublishingIntoList
    """
    Keeps :attr:`statechart` in step, taking it from :attr:`executor`.
    """

    follower: StatechartSynchronizer
    """
    Keeps a copy of :attr:`statechart` built from its document in step.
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
    follower = synchronizer_of(
        statechart=copy_from_document(statechart=statechart), node_name="client"
    )
    publisher = unstarted_ticked_synchronizer(node_name="server")
    publisher.node_states_repeat_period = timedelta(hours=1)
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


def test_a_block_marked_received_while_it_is_open_was_received() -> None:
    """
    Such as the block in which a statechart takes over a child another copy chose.
    """
    statechart = empty_statechart()

    with statechart.modify():
        statechart.add_node(node=node_arriving_at_once(name="chosen elsewhere"))
        statechart.structure_change_recorder.mark_open_block_received()

    assert statechart.structure_change_recorder.change_blocks[-1].was_received


def test_the_block_after_one_marked_received_was_made_again() -> None:
    statechart = empty_statechart()
    with statechart.modify():
        statechart.add_node(node=node_arriving_at_once(name="chosen elsewhere"))
        statechart.structure_change_recorder.mark_open_block_received()

    statechart.add_node(node=node_arriving_at_once(name="made here"))

    assert not statechart.structure_change_recorder.change_blocks[-1].was_received


# %% the statechart of an executor


def test_a_synchronizer_takes_the_statechart_its_executor_compiles(
    followed_run: FollowedRun,
) -> None:
    assert followed_run.publisher.statechart is followed_run.statechart


def test_the_next_statechart_an_executor_compiles_starts_a_stream_of_its_own(
    followed_run: FollowedRun,
) -> None:
    followed_run.publisher.take_published()
    next_statechart = Statechart(context=followed_run.executor.context)
    next_statechart.add_node(node=ConstTrueNode(name="next"))

    followed_run.executor.compile(statechart=next_statechart)

    first_position = ReceivedMessage.from_json(
        content=followed_run.publisher.take_published()[0]
    ).position
    assert first_position.origin.model_id == next_statechart.statechart_id
    assert first_position.sequence_number == 1


def test_a_copy_receives_the_nodes_an_executor_adds_before_it_compiles_again(
    statechart_context: StatechartContext,
) -> None:
    """
    An executor that prepares a statechart takes it, adds nodes, and only then compiles
    it, taking it a second time.
    """
    statechart = Statechart(context=statechart_context)
    statechart.add_node(node=ConstTrueNode(name="planned"))
    follower = synchronizer_of(
        statechart=copy_from_document(statechart=statechart), node_name="client"
    )
    publisher = unstarted_ticked_synchronizer(node_name="server")
    executor = StatechartExecutor(context=statechart_context, extensions=[publisher])

    Executor.compile(executor, statechart=statechart)
    statechart.add_node(node=ConstTrueNode(name="added while preparing"))
    executor.compile(statechart=statechart)
    deliver(publisher=publisher, receiver=follower)

    assert structure(statechart=follower.statechart) == structure(statechart=statechart)


def test_a_copy_follows_the_next_run_of_the_same_statechart(
    statechart_context: StatechartContext,
) -> None:
    """
    A server runs every goal in one process, so the runs of two goals carrying the same
    statechart are published under the same origin.
    """
    statechart = Statechart(context=statechart_context)
    statechart.add_node(node=CountTicks(name="delay", ticks=2))
    document = json.loads(json.dumps(statechart.to_json()))
    publisher = unstarted_ticked_synchronizer(node_name="server")
    follower = unstarted_synchronizer(node_name="client")
    for _ in range(2):
        running = Statechart.from_json(data=document, context=statechart_context)
        follower.start_synchronizing(
            statechart=copy_from_document(statechart=statechart)
        )
        executor = StatechartExecutor(
            context=statechart_context, extensions=[publisher]
        )
        executor.compile(statechart=running)
        for _ in range(4):
            executor.tick()
        deliver(publisher=publisher, receiver=follower)

    assert follower.statechart.life_cycle_state == running.life_cycle_state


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


def test_a_change_of_only_the_last_observations_is_published(
    followed_run: FollowedRun,
) -> None:
    """
    The history of a statechart does not record the last observations.
    """
    followed_run.executor.tick()
    followed_run.publisher.take_published()
    delay = next(node for node in followed_run.statechart.nodes if node.name == "delay")
    followed_run.statechart.last_observation_state[delay] = ObservationStateValue.TRUE

    updates = followed_run.publisher.take_unpublished_updates(tick_count=0)

    assert [update.node_states.last_observation_values for update in updates] == [
        ReportedNodeStates.from_statechart(
            statechart=followed_run.statechart,
            tick_count=0,
            position=StreamPosition(origin=followed_run.publisher.origin),
            ticking_framework=followed_run.publisher.ticking_framework,
        ).last_observation_values
    ]


def test_a_received_block_is_not_published() -> None:
    """
    Its maker publishes it, so publishing it again would send it back.
    """
    sender = statechart_with_a_sequence_and_nested_composites()
    receiver = empty_statechart()
    synchronizer = ticked_synchronizer_of(statechart=receiver)
    replay(blocks=sender.structure_change_recorder.change_blocks, receiver=receiver)

    updates = synchronizer.take_unpublished_updates(tick_count=0)

    assert [update.change_block for update in updates] == [None] * len(updates)


def test_the_updates_require_what_the_other_streams_of_the_process_contain() -> None:
    """
    A change block may refer to what another stream changed, such as a body the world of
    the process added.
    """
    world = ParticipantOfAnotherStream(node_name="world")
    world_change = world.publish_change()
    statechart = empty_statechart()
    synchronizer = ticked_synchronizer_of(
        statechart=statechart, required_participants=[world]
    )
    statechart.add_node(node=node_arriving_at_once(name="added"))

    updates = synchronizer.take_unpublished_updates(tick_count=0)

    assert [update.required_positions for update in updates] == [[world_change]] * (
        len(updates)
    )


# %% applying the updates of another copy


def test_a_copy_holds_the_structure_and_the_states_of_the_running_statechart(
    followed_run: FollowedRun,
) -> None:
    """
    The child joined after the document was handed over, and its states follow.
    """
    for _ in range(4):
        followed_run.executor.tick()

    deliver(publisher=followed_run.publisher, receiver=followed_run.follower)

    assert structure(statechart=followed_run.follower.statechart) == structure(
        statechart=followed_run.statechart
    )
    assert (
        followed_run.follower.statechart.life_cycle_state
        == followed_run.statechart.life_cycle_state
    )


def test_a_copy_applies_an_update_once(followed_run: FollowedRun) -> None:
    """
    A copy subscribed twice receives every update twice.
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


def test_a_copy_ignores_the_echo_of_its_own_updates(
    followed_run: FollowedRun,
) -> None:
    for _ in range(4):
        followed_run.executor.tick()
    structure_before = structure(statechart=followed_run.statechart)

    deliver(publisher=followed_run.publisher, receiver=followed_run.publisher)

    assert structure(statechart=followed_run.statechart) == structure_before


def test_a_copy_ignores_the_updates_of_another_statechart(
    followed_run: FollowedRun,
) -> None:
    other_statechart = statechart_with_a_sequence_and_nested_composites()
    other_synchronizer = ticked_synchronizer_of(statechart=other_statechart)
    structure_before = structure(statechart=followed_run.follower.statechart)
    other_statechart.add_node(node=node_arriving_at_once(name="added"))
    other_synchronizer.publish_changes(tick_count=0)

    deliver(publisher=other_synchronizer, receiver=followed_run.follower)

    assert structure(statechart=followed_run.follower.statechart) == structure_before


def test_a_copy_holds_an_update_back_until_its_process_caught_up(
    statechart_context: StatechartContext,
) -> None:
    """
    The update may refer to what the other stream changed, such as a body the world of
    the publishing process added, which the receiving process has to hold first.
    """
    server_world = ParticipantOfAnotherStream(node_name="server_world")
    client_world = ParticipantOfAnotherStream(node_name="client_world")
    statechart = Statechart(context=statechart_context)
    client = synchronizer_of(
        statechart=copy_from_document(statechart=statechart),
        node_name="client",
        required_participants=[client_world],
    )
    server = ticked_synchronizer_of(
        statechart=statechart, required_participants=[server_world]
    )
    world_change = server_world.publish_change()
    statechart.add_node(node=node_arriving_at_once(name="added"))
    server.publish_changes(tick_count=0)
    deliver(publisher=server, receiver=client)
    structure_while_held_back = structure(statechart=client.statechart)

    client_world.record_applied(position=world_change)
    client.apply_ready_messages()

    assert structure_while_held_back == []
    assert structure(statechart=client.statechart) == structure(statechart=statechart)


# %% an update that cannot be applied


@dataclass(kw_only=True)
class UpdateFailingBeforeAnother:
    """
    A client that held back an update of the server it cannot apply and, behind it, an
    update of a third copy it can apply, until its world caught up.
    """

    client: StatechartSynchronizer
    """
    Keeps the copy of the client in step.
    """

    server: TickedSynchronizerPublishingIntoList
    """
    Published the states of a node the copy of the client does not hold.
    """

    third: TickedSynchronizerPublishingIntoList
    """
    Published a node it added to its copy.
    """


@pytest.fixture
def update_failing_before_another(
    statechart_context: StatechartContext,
) -> UpdateFailingBeforeAnother:
    """
    Both updates are held back, and the world of the client caught up meanwhile.
    """
    server_world = ParticipantOfAnotherStream(node_name="server_world")
    client_world = ParticipantOfAnotherStream(node_name="client_world")
    statechart = Statechart(context=statechart_context)
    client = synchronizer_of(
        statechart=copy_from_document(statechart=statechart),
        node_name="client",
        required_participants=[client_world],
    )
    third = ticked_synchronizer_of(
        statechart=copy_from_document(statechart=statechart), node_name="third"
    )
    statechart.add_node(node=node_arriving_at_once(name="never published"))
    server = ticked_synchronizer_of(
        statechart=statechart, required_participants=[server_world]
    )
    world_change = server_world.publish_change()
    server.publish_changes(tick_count=0)
    third.statechart.add_node(node=node_arriving_at_once(name="added by the third"))
    third.publish_changes(tick_count=0)
    deliver(publisher=server, receiver=client)
    deliver(publisher=third, receiver=client)
    client_world.record_applied(position=world_change)
    return UpdateFailingBeforeAnother(client=client, server=server, third=third)


def test_the_updates_behind_one_that_cannot_be_applied_are_applied(
    update_failing_before_another: UpdateFailingBeforeAnother,
) -> None:
    client = update_failing_before_another.client

    client.apply_ready_messages()

    assert structure(statechart=client.statechart) == structure(
        statechart=update_failing_before_another.third.statechart
    )


def test_an_update_that_cannot_be_applied_is_a_divergence_from_its_publisher(
    update_failing_before_another: UpdateFailingBeforeAnother,
) -> None:
    client = update_failing_before_another.client
    server = update_failing_before_another.server

    client.apply_ready_messages()

    assert (
        client.divergence_from(publisher=server.origin).position
        == server.latest_published_position
    )
    assert (
        client.divergence_from(publisher=update_failing_before_another.third.origin)
        is None
    )


def test_a_copy_that_cannot_apply_an_update_does_not_catch_up_with_it(
    update_failing_before_another: UpdateFailingBeforeAnother,
) -> None:
    assert not update_failing_before_another.client.wait_until_caught_up(
        positions=[update_failing_before_another.server.latest_published_position],
        timeout=timedelta(seconds=0),
    )


# %% two copies changing the statechart


@dataclass(kw_only=True)
class ClientChangeAppliedOnTheServer:
    """
    A block the client made, published and applied on the server.
    """

    server: TickedSynchronizerPublishingIntoList
    """
    Keeps the statechart of the server in step.
    """

    client: TickedSynchronizerPublishingIntoList
    """
    Keeps the copy of the client in step.
    """


@pytest.fixture
def client_change_applied_on_the_server(
    statechart_context: StatechartContext,
) -> ClientChangeAppliedOnTheServer:
    """
    A node the client added to its copy of a statechart the server holds.
    """
    statechart = Statechart(context=statechart_context)
    server = ticked_synchronizer_of(statechart=statechart)
    client = ticked_synchronizer_of(
        statechart=copy_from_document(statechart=statechart), node_name="client"
    )
    client.statechart.add_node(node=node_arriving_at_once(name="added"))
    client.publish_changes(tick_count=0)
    deliver(publisher=client, receiver=server)
    server.apply_ready_messages()
    return ClientChangeAppliedOnTheServer(server=server, client=client)


def test_the_updates_require_what_the_copy_applied_of_the_other_copies(
    client_change_applied_on_the_server: ClientChangeAppliedOnTheServer,
) -> None:
    """
    A block of the server may refer to a node the client added.
    """
    server = client_change_applied_on_the_server.server
    client = client_change_applied_on_the_server.client

    updates = server.take_unpublished_updates(tick_count=0)

    assert [update.required_positions for update in updates] == [
        [client.latest_published_position]
    ] * len(updates)


def test_a_copy_caught_up_with_what_it_published_itself(
    client_change_applied_on_the_server: ClientChangeAppliedOnTheServer,
) -> None:
    server = client_change_applied_on_the_server.server
    client = client_change_applied_on_the_server.client
    server.publish_changes(tick_count=0)

    deliver(publisher=server, receiver=client)
    client.apply_ready_messages()

    assert client.has_caught_up_with(position=server.latest_published_position)


def test_a_ticked_copy_applies_an_update_before_its_next_tick(
    statechart_context: StatechartContext,
) -> None:
    """
    An update arriving while the copy ticks would change it in the middle of a tick.
    """
    statechart = Statechart(context=statechart_context)
    statechart.add_node(node=CountTicks(name="delay", ticks=10))
    server = unstarted_ticked_synchronizer(node_name="server")
    executor = StatechartExecutor(context=statechart_context, extensions=[server])
    executor.compile(statechart=statechart)
    client = ticked_synchronizer_of(
        statechart=copy_from_document(statechart=statechart), node_name="client"
    )
    client.statechart.add_node(node=node_arriving_at_once(name="added"))
    client.publish_changes(tick_count=0)
    deliver(publisher=client, receiver=server)
    structure_before_the_tick = structure(statechart=statechart)

    executor.tick()

    assert structure_before_the_tick != structure(statechart=client.statechart)
    assert structure(statechart=statechart) == structure(statechart=client.statechart)


def test_a_ticked_copy_does_not_publish_back_a_block_it_applied(
    statechart_context: StatechartContext,
) -> None:
    """
    Applying the block compiles the ticked copy again, which publishes what it changed.
    """
    statechart = Statechart(context=statechart_context)
    statechart.add_node(node=CountTicks(name="delay", ticks=10))
    server = unstarted_ticked_synchronizer(node_name="server")
    executor = StatechartExecutor(context=statechart_context, extensions=[server])
    executor.compile(statechart=statechart)
    client = ticked_synchronizer_of(
        statechart=copy_from_document(statechart=statechart), node_name="client"
    )
    deliver(publisher=server, receiver=client)
    client.apply_ready_messages()
    client.statechart.add_node(node=node_arriving_at_once(name="added"))
    client.publish_changes(tick_count=0)
    deliver(publisher=client, receiver=server)

    executor.tick()
    deliver(publisher=server, receiver=client)
    client.apply_ready_messages()

    assert [node.name for node in client.statechart.nodes] == ["delay", "added"]


# %% what a copy builds of the nodes another copy adds


def node_looking_at_the_scene() -> NodeSucceedingOnObservingTrue:
    """
    :return: A node the perception framework ticks.
    """
    return NodeSucceedingOnObservingTrue(
        name="look at the scene",
        observation=ObservationStateValue.TRUE,
        ticking_framework=Framework.ROBOKUDO,
    )


def follower_in(
    *, framework: Framework, statechart: Statechart
) -> StatechartSynchronizer:
    """
    :return: A synchronizer of a process of `framework` that keeps the copy of
        `statechart` it read from its document in step.
    """
    return synchronizer_of(
        statechart=Statechart.from_json(
            data=json.loads(json.dumps(statechart.to_json())),
            context=StatechartContext(world=World(), framework=framework),
            **ReadingFramework(reader=framework).create_kwargs(),
        ),
        node_name=f"{framework} process",
    )


def test_a_copy_of_the_framework_ticking_an_added_node_builds_it(
    followed_run: FollowedRun,
) -> None:
    """
    The copy that added it publishes it whole, see
    :class:`~cramph.node.ReadingFramework`.
    """
    follower = follower_in(
        framework=Framework.ROBOKUDO, statechart=followed_run.statechart
    )
    followed_run.publisher.take_published()
    added = node_looking_at_the_scene()
    followed_run.statechart.add_node(node=added)
    followed_run.executor.tick()

    deliver(publisher=followed_run.publisher, receiver=follower)

    assert type(follower.statechart.get_node_by_id(node_id=added._node_id)) is type(
        added
    )


def test_a_copy_of_another_framework_builds_a_stand_in_for_an_added_node(
    followed_run: FollowedRun,
) -> None:
    follower = follower_in(
        framework=Framework.GISKARDPY, statechart=followed_run.statechart
    )
    followed_run.publisher.take_published()
    added = node_looking_at_the_scene()
    followed_run.statechart.add_node(node=added)
    followed_run.executor.tick()

    deliver(publisher=followed_run.publisher, receiver=follower)

    assert (
        type(follower.statechart.get_node_by_id(node_id=added._node_id))
        is added.stand_in_type
    )


# %% following one statechart after another


def test_the_next_statechart_drops_the_updates_held_back_for_the_one_before(
    statechart_context: StatechartContext,
) -> None:
    """
    An update held back for a statechart that is no longer followed would keep every
    later update waiting behind it.
    """
    world_never_catching_up = ParticipantOfAnotherStream(node_name="world")
    unreachable = ParticipantOfAnotherStream(node_name="unreachable")
    first = Statechart(context=statechart_context)
    server = ticked_synchronizer_of(
        statechart=first, required_participants=[unreachable]
    )
    client = synchronizer_of(
        statechart=copy_from_document(statechart=first),
        node_name="client",
        required_participants=[world_never_catching_up],
    )
    unreachable.publish_change()
    first.add_node(node=node_arriving_at_once(name="held back"))
    server.publish_changes(tick_count=0)
    deliver(publisher=server, receiver=client)
    second = Statechart(context=statechart_context)
    second_server = ticked_synchronizer_of(statechart=second)
    client.start_synchronizing(statechart=copy_from_document(statechart=second))
    second.add_node(node=node_arriving_at_once(name="added"))
    second_server.publish_changes(tick_count=0)

    deliver(publisher=second_server, receiver=client)

    assert structure(statechart=client.statechart) == structure(statechart=second)


def test_a_copy_that_published_follows_the_next_statechart(
    client_change_applied_on_the_server: ClientChangeAppliedOnTheServer,
    statechart_context: StatechartContext,
) -> None:
    """
    An update requires nothing of the streams of a statechart kept in step before, which
    the receiver counts in its own stream no longer.
    """
    server = client_change_applied_on_the_server.server
    client = client_change_applied_on_the_server.client
    next_statechart = Statechart(context=statechart_context)
    client.start_synchronizing(
        statechart=copy_from_document(statechart=next_statechart)
    )
    server.start_synchronizing(statechart=next_statechart)
    next_statechart.add_node(node=node_arriving_at_once(name="added"))
    server.publish_changes(tick_count=0)

    deliver(publisher=server, receiver=client)
    client.apply_ready_messages()

    assert structure(statechart=client.statechart) == structure(
        statechart=next_statechart
    )


def test_a_copy_handed_over_again_forgets_the_updates_it_could_not_apply(
    update_failing_before_another: UpdateFailingBeforeAnother,
) -> None:
    """
    A statechart compiled again is handed over to every copy as a whole, which makes the
    copies equal again.
    """
    client = update_failing_before_another.client
    server = update_failing_before_another.server
    client.apply_ready_messages()

    client.start_synchronizing(
        statechart=copy_from_document(statechart=server.statechart)
    )

    assert client.divergence_from(publisher=server.origin) is None


def test_an_update_arriving_while_the_next_statechart_is_followed_is_not_applied_to_it(
    statechart_context: StatechartContext,
) -> None:
    """
    The update names the statechart followed before, so it must not reach the next one,
    however the two threads interleave.
    """
    first = Statechart(context=statechart_context)
    server = ticked_synchronizer_of(statechart=first)
    client = synchronizer_of(
        statechart=copy_from_document(statechart=first), node_name="client"
    )
    first.add_node(node=node_arriving_at_once(name="added to the first"))
    server.publish_changes(tick_count=0)
    [content] = server.take_published()
    received = ReceivedMessage.from_json(content=content)
    second = Statechart(context=statechart_context)
    next_statechart = copy_from_document(statechart=second)
    statechart_id = StatechartIdReplacingTheStatechart(
        statechart_id=first.statechart_id,
        synchronizer=client,
        next_statechart=next_statechart,
    )
    origin = replace(received.position.origin, model_id=statechart_id)

    client.receive(
        received=replace(received, position=replace(received.position, origin=origin))
    )
    statechart_id.replacing.join()

    assert client.statechart is next_statechart
    assert structure(statechart=next_statechart) == structure(statechart=second)


# %% waiting for the updates of another copy


def test_no_update_is_applied_while_the_updates_are_held_back(
    followed_run: FollowedRun,
) -> None:
    """
    The copy may be changed meanwhile, such as by a child the client chooses on it.
    """
    for _ in range(4):
        followed_run.executor.tick()
    published = followed_run.publisher.take_published()
    structure_before = structure(statechart=followed_run.follower.statechart)
    receiving = threading.Thread(
        target=lambda: [
            followed_run.follower.receive(
                received=ReceivedMessage.from_json(content=content)
            )
            for content in published
        ]
    )

    with followed_run.follower.holding_updates_back():
        receiving.start()
        receiving.join(timeout=0.2)
        structure_while_held_back = structure(
            statechart=followed_run.follower.statechart
        )
    receiving.join()

    assert structure_while_held_back == structure_before
    assert structure(statechart=followed_run.follower.statechart) == structure(
        statechart=followed_run.statechart
    )


def test_a_copy_that_caught_up_with_a_position_says_so(
    followed_run: FollowedRun,
) -> None:
    for _ in range(4):
        followed_run.executor.tick()
    deliver(publisher=followed_run.publisher, receiver=followed_run.follower)

    assert followed_run.follower.wait_until_caught_up(
        positions=[followed_run.publisher.latest_published_position],
        timeout=timedelta(seconds=0),
    )


def test_a_copy_applies_what_it_held_back_while_it_waits_for_a_position(
    statechart_context: StatechartContext,
) -> None:
    """
    The world of the process may catch up without an update of the statechart arriving
    that would release the ones held back.
    """
    server_world = ParticipantOfAnotherStream(node_name="server_world")
    client_world = ParticipantOfAnotherStream(node_name="client_world")
    statechart = Statechart(context=statechart_context)
    client = synchronizer_of(
        statechart=copy_from_document(statechart=statechart),
        node_name="client",
        required_participants=[client_world],
    )
    server = ticked_synchronizer_of(
        statechart=statechart, required_participants=[server_world]
    )
    world_change = server_world.publish_change()
    statechart.add_node(node=node_arriving_at_once(name="added"))
    server.publish_changes(tick_count=0)
    deliver(publisher=server, receiver=client)
    client_world.record_applied(position=world_change)

    assert client.wait_until_caught_up(
        positions=[server.latest_published_position], timeout=timedelta(seconds=0)
    )


def test_a_copy_that_does_not_catch_up_in_time_says_so(
    followed_run: FollowedRun,
) -> None:
    followed_run.executor.tick()

    assert not followed_run.follower.wait_until_caught_up(
        positions=[followed_run.publisher.latest_published_position],
        timeout=timedelta(seconds=0),
    )
