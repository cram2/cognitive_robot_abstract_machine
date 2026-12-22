"""
Tests that a process joining a running statechart, such as an inspector, starts from a
snapshot the ticking copy takes between two ticks, and then follows its stream as an
observer that holds only the structure and the states of the nodes.
"""

from __future__ import annotations

import json

from cramph.statechart_stream import StatechartObserver
from krrood.adapters.json_serializer import JSONData
from krrood_synchronization.messages import Sender

from ..dataset.statechart_stream_mimics import ParticipantOfAnotherStream
from .test_statechart_changes import structure
from .test_statechart_stream import (
    FollowedRun,
    deliver,
    followed_run,
    node_looking_at_the_scene,
)

# %% helpers


def taken_snapshot(*, followed_run: FollowedRun) -> JSONData:
    """
    :return: The serialized snapshot the running copy of `followed_run` takes at its
        next tick, after a trip through a JSON string.
    """
    request = followed_run.publisher.request_snapshot()
    followed_run.executor.tick()
    return json.loads(json.dumps(request.result(timeout=0)))


def observer_of(*, snapshot: JSONData) -> StatechartObserver:
    """
    :return: An observer of another process that started from `snapshot`.
    """
    observer = StatechartObserver(sender=Sender(node_name="inspector", process_id=2))
    observer.start_observing(snapshot=snapshot)
    return observer


# %% taking a snapshot


def test_a_snapshot_is_taken_only_once_the_running_copy_published_again(
    followed_run: FollowedRun,
) -> None:
    request = followed_run.publisher.request_snapshot()
    done_before_the_tick = request.done()

    followed_run.executor.tick()

    assert not done_before_the_tick
    assert request.done()


def test_a_snapshot_contains_what_the_running_copy_published_so_far(
    followed_run: FollowedRun,
) -> None:
    observer = observer_of(snapshot=taken_snapshot(followed_run=followed_run))

    assert observer.has_caught_up_with(
        position=followed_run.publisher.latest_published_position
    )


def test_a_snapshot_holds_the_statechart_it_was_taken_of(
    followed_run: FollowedRun,
) -> None:
    observer = observer_of(snapshot=taken_snapshot(followed_run=followed_run))

    assert observer.statechart.statechart_id == followed_run.statechart.statechart_id
    assert structure(statechart=observer.statechart) == structure(
        statechart=followed_run.statechart
    )


def test_an_observer_starts_with_the_states_the_snapshot_was_taken_with(
    followed_run: FollowedRun,
) -> None:
    """
    The running copy may publish nothing after the snapshot, as when it ended.
    """
    for _ in range(4):
        followed_run.executor.tick()

    observer = observer_of(snapshot=taken_snapshot(followed_run=followed_run))

    assert (
        observer.statechart.life_cycle_state == followed_run.statechart.life_cycle_state
    )
    assert (
        observer.statechart.observation_state
        == followed_run.statechart.observation_state
    )


# %% observing from a snapshot


def test_an_observer_joining_a_run_holds_its_later_structure_and_states(
    followed_run: FollowedRun,
) -> None:
    """
    The messages published before the snapshot reach the observer too, as those the
    topic kept for it do, and are left out.
    """
    followed_run.executor.tick()
    snapshot = taken_snapshot(followed_run=followed_run)
    observer = observer_of(snapshot=snapshot)

    for _ in range(4):
        followed_run.executor.tick()
    deliver(publisher=followed_run.publisher, receiver=observer)

    assert structure(statechart=observer.statechart) == structure(
        statechart=followed_run.statechart
    )
    assert (
        observer.statechart.life_cycle_state == followed_run.statechart.life_cycle_state
    )


def test_an_observer_reads_every_node_a_framework_ticks_as_a_stand_in(
    followed_run: FollowedRun,
) -> None:
    added = node_looking_at_the_scene()
    followed_run.statechart.add_node(node=added)

    observer = observer_of(snapshot=taken_snapshot(followed_run=followed_run))

    assert (
        type(observer.statechart.get_node_by_id(node_id=added._node_id))
        is added.stand_in_type
    )


def test_an_observer_applies_updates_building_on_models_it_does_not_keep(
    followed_run: FollowedRun,
) -> None:
    world = ParticipantOfAnotherStream(node_name="world of the server")
    world.publish_change()
    followed_run.publisher.required_participants.append(world)
    observer = observer_of(snapshot=taken_snapshot(followed_run=followed_run))

    followed_run.executor.tick()
    deliver(publisher=followed_run.publisher, receiver=observer)

    assert observer.has_caught_up_with(
        position=followed_run.publisher.latest_published_position
    )
