"""
Observations that carry data beside their truth value.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue, Observation, ObservationStateValue
from cramph.executor import StatechartExecutor
from cramph.reported_statechart import ReportedNodeStates
from cramph.statechart import Statechart
from krrood.adapters.json_serializer import from_json, to_json
from krrood_spatial_math.spatial_types import Pose3Dimensional
from krrood_synchronization.messages import MessageOrigin, Sender, StreamPosition
from semantic_digital_twin.world import World

from ..dataset.observation_data_mimics import (
    FoundItems,
    NodeObservingTheGivenResult,
    NodeRecordingWhatItsPredecessorObserved,
    NodeSucceedingWithTheGivenResult,
    RoundedMeasurement,
    SearchedPlaces,
    SeenImages,
    SeenPose,
)

# %% running a statechart


def _run(statechart: Statechart) -> StatechartExecutor:
    """
    :param statechart: The statechart to run.
    :return: An executor that compiled `statechart`, which already ticked once.
    """
    executor = StatechartExecutor(context=statechart.context)
    executor.compile(statechart=statechart)
    return executor


def _statechart_observing(node: NodeObservingTheGivenResult) -> StatechartExecutor:
    """
    :param node: The only node of the statechart.
    :return: An executor running a statechart of `node`, ticked once after it started.
    """
    statechart = Statechart(context=StatechartContext(world=World()))
    statechart.add_node(node=node)
    executor = _run(statechart)
    executor.tick()
    return executor


# %% truth values of observation data


def test_data_counting_as_true_makes_the_observation_true() -> None:
    found = FoundItems(item_names=["cup"])
    node = NodeObservingTheGivenResult(tick_result=found)
    _statechart_observing(node)

    assert node.observation_state == found.truth_value
    assert node.observation_data is found


def test_data_counting_as_false_makes_the_observation_false() -> None:
    searched = SearchedPlaces(place_names=["table"])
    node = NodeObservingTheGivenResult(tick_result=searched)
    _statechart_observing(node)

    assert node.observation_state == searched.truth_value
    assert node.observation_data is searched


def test_observing_nothing_leaves_the_observation_unknown_without_data() -> None:
    node = NodeObservingTheGivenResult(tick_result=None)
    _statechart_observing(node)

    assert node.observation_state == ObservationStateValue.UNKNOWN
    assert node.observation_data is None


def test_a_truth_value_alone_clears_the_data_observed_before() -> None:
    node = NodeObservingTheGivenResult(tick_result=FoundItems(item_names=["cup"]))
    executor = _statechart_observing(node)

    node.tick_result = ObservationStateValue.TRUE
    executor.tick()

    assert node.observation_state == ObservationStateValue.TRUE
    assert node.observation_data is None


# %% comparing observation data


def _seen_images(brightness: float) -> SeenImages:
    """
    :param brightness: The value of every pixel.
    :return: Newly created images that all have this brightness.
    """
    return SeenImages(
        image=np.full((2, 3), brightness),
        images_by_camera={"wrist": [np.full((2, 2), brightness)]},
    )


def test_data_holding_equal_arrays_is_equal() -> None:
    assert _seen_images(1.0) == _seen_images(1.0)


@pytest.mark.parametrize(
    "other",
    [
        SeenImages(
            image=np.zeros((2, 3)), images_by_camera={"wrist": [np.ones((2, 2))]}
        ),
        SeenImages(
            image=np.ones((2, 3)), images_by_camera={"wrist": [np.zeros((2, 2))]}
        ),
        SeenImages(image=np.ones((2, 3)), images_by_camera={"head": [np.ones((2, 2))]}),
        SeenImages(image=np.ones((2, 3)), images_by_camera={"wrist": []}),
        FoundItems(item_names=[]),
        None,
    ],
)
def test_data_differing_from_other_data_in_one_place_is_not_equal(other) -> None:
    assert _seen_images(1.0) != other


def test_data_defining_its_own_equality_keeps_it() -> None:
    assert RoundedMeasurement(measured_value=1.1) == RoundedMeasurement(
        measured_value=0.9
    )


# %% passing observation data on


def test_a_later_node_reads_the_data_an_ended_node_observed() -> None:
    found = FoundItems(item_names=["cup"])
    statechart = Statechart(context=StatechartContext(world=World()))
    finder = NodeSucceedingWithTheGivenResult(tick_result=found)
    reader = NodeRecordingWhatItsPredecessorObserved(predecessor=finder)
    statechart.add_node(node=Sequence(nodes=[finder, reader]))
    executor = _run(statechart)

    for _ in range(4):
        executor.tick()

    assert finder.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert reader.observation_seen_on_start is found
    assert finder.last_observation_data is found


def test_an_ended_node_keeps_its_last_data_but_no_longer_observes_it() -> None:
    found = FoundItems(item_names=["cup"])
    statechart = Statechart(context=StatechartContext(world=World()))
    finder = NodeSucceedingWithTheGivenResult(tick_result=found)
    statechart.add_node(node=finder)
    executor = _run(statechart)

    for _ in range(4):
        executor.tick()

    assert finder.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert finder.observation_data is None
    assert finder.last_observation_data is found


def test_a_reset_clears_the_observation_data() -> None:
    node = NodeObservingTheGivenResult(tick_result=FoundItems(item_names=["cup"]))
    executor = _statechart_observing(node)

    node.statechart.request_reset(node=node)
    executor.tick()

    assert node.observation_data is None
    assert node.last_observation_data is None


# %% recording observation data


def test_the_history_records_data_only_on_the_tick_it_changes() -> None:
    found = FoundItems(item_names=["cup"])
    node = NodeObservingTheGivenResult(tick_result=found)
    executor = _statechart_observing(node)

    for _ in range(3):
        executor.tick()

    recorded = [
        item.observation_data_changes[node]
        for item in node.statechart.state_history.items
        if node in item.observation_data_changes
    ]
    assert recorded == [found]


def test_ticks_that_change_nothing_after_data_was_observed_are_not_recorded() -> None:
    node = NodeObservingTheGivenResult(tick_result=FoundItems(item_names=["cup"]))
    executor = _statechart_observing(node)
    recorded = len(node.statechart.state_history.items)

    for _ in range(3):
        executor.tick()

    assert len(node.statechart.state_history.items) == recorded


def test_the_history_records_an_array_only_on_the_tick_it_changes() -> None:
    first, unchanged, changed = _seen_images(1.0), _seen_images(1.0), _seen_images(2.0)
    node = NodeObservingTheGivenResult(tick_result=first)
    executor = _statechart_observing(node)
    for seen in (unchanged, changed):
        node.tick_result = seen
        executor.tick()

    recorded = [
        item.observation_data_changes[node]
        for item in executor.statechart.state_history.items
        if node in item.observation_data_changes
    ]
    assert recorded == [first, changed]


def test_the_history_records_when_data_is_cleared() -> None:
    found = FoundItems(item_names=["cup"])
    node = NodeObservingTheGivenResult(tick_result=found)
    executor = _statechart_observing(node)

    node.tick_result = ObservationStateValue.TRUE
    for _ in range(2):
        executor.tick()

    recorded = [
        item.observation_data_changes[node]
        for item in node.statechart.state_history.items
        if node in item.observation_data_changes
    ]
    assert recorded == [found, None]


def test_the_history_tells_the_data_a_node_held_at_an_earlier_tick() -> None:
    found = FoundItems(item_names=["cup"])
    node = NodeObservingTheGivenResult(tick_result=found)
    executor = _statechart_observing(node)
    tick_found = node.statechart.context.tick_count

    searched = SearchedPlaces(place_names=["table"])
    node.tick_result = searched
    executor.tick()

    history = node.statechart.state_history
    assert history.observation_data_at(node=node, tick=tick_found) is found
    assert (
        history.observation_data_at(node=node, tick=node.statechart.context.tick_count)
        is searched
    )


# %% reporting observation data


def _report_of(executor: StatechartExecutor) -> ReportedNodeStates:
    """
    :param executor: The executor of the reported statechart.
    :return: The states of every node of its statechart as of its latest tick.
    """
    return ReportedNodeStates.from_statechart(
        statechart=executor.statechart,
        tick_count=executor.tick_count,
        position=StreamPosition(
            origin=MessageOrigin(sender=Sender(node_name="server", process_id=0))
        ),
        ticking_framework=None,
    )


def test_a_copy_takes_over_the_reported_observation_data() -> None:
    found = FoundItems(item_names=["cup"])
    server_node = NodeObservingTheGivenResult(name="finder", tick_result=found)
    server = Statechart(context=StatechartContext(world=World()))
    server.add_node(node=server_node)
    copy = Statechart.from_json(
        data=json.loads(json.dumps(server.to_json())),
        context=StatechartContext(world=World()),
    )
    executor = _run(server)
    executor.tick()

    report = _report_of(executor)
    from_json(json.loads(json.dumps(to_json(report)))).apply(statechart=copy)

    copied_node = next(node for node in copy.nodes if node.name == "finder")
    assert copied_node.observation_data == found
    assert copied_node.last_observation_data == found


def test_a_report_holds_data_a_node_still_observes_only_once() -> None:
    node = NodeObservingTheGivenResult(tick_result=FoundItems(item_names=["cup"]))
    executor = _statechart_observing(node)

    report = _report_of(executor)

    assert report.observation_data == {node._node_id: node.observation_data}
    assert report.last_observation_data == {}


def test_a_copy_takes_over_the_data_an_ended_node_observed_last() -> None:
    finder = NodeSucceedingWithTheGivenResult(
        tick_result=FoundItems(item_names=["cup"])
    )
    server = Statechart(context=StatechartContext(world=World()))
    server.add_node(node=finder)
    copy = Statechart.from_json(
        data=json.loads(json.dumps(server.to_json())),
        context=StatechartContext(world=World()),
    )
    executor = _run(server)
    executor.tick()
    executor.tick()
    assert finder.observation_data is None

    from_json(json.loads(json.dumps(to_json(_report_of(executor))))).apply(
        statechart=copy
    )

    copied_finder = copy.get_node_by_id(node_id=finder._node_id)
    assert copied_finder.observation_data is None
    assert copied_finder.last_observation_data == finder.last_observation_data


@pytest.mark.parametrize(
    "seen",
    [
        SeenPose(pose=Pose3Dimensional.from_xyz_rpy(x=1.0, yaw=0.5)),
        _seen_images(1.0),
    ],
)
def test_equal_data_received_again_is_recorded_once(seen: Observation) -> None:
    """
    Every report builds the data anew, so only its value tells that it did not change.
    """
    node = NodeObservingTheGivenResult(tick_result=seen)
    server = Statechart(context=StatechartContext(world=World()))
    server.add_node(node=node)
    copy = Statechart.from_json(
        data=json.loads(json.dumps(server.to_json())),
        context=StatechartContext(world=World()),
    )
    executor = _run(server)
    executor.tick()
    report = _report_of(executor)
    serialized_report = json.dumps(to_json(report))

    from_json(json.loads(serialized_report)).apply(statechart=copy)
    recorded = len(copy.state_history.items)
    from_json(json.loads(serialized_report)).apply(statechart=copy)

    assert len(copy.state_history.items) == recorded
    assert from_json(json.loads(serialized_report)).reports_same_states_as(other=report)
