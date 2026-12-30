"""
Tests of the joint paths planned once they start, and of retracing the joint states of
the last control cycles.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest
from cramph.composites import (
    Parallel,
    PausedUntilTrue,
    Sequence,
    StoppedWhenTrue,
    TryInOrder,
)
from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue
from cramph.executor import StatechartExecutor
from cramph.monitors import CountTicks
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.mixins import HasDegreesOfFreedomParameter
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.monitors.joint_monitors import RecentJointStates
from giskardpy.motion_statechart.tasks.joint_tasks import (
    JointPositionList,
    JointState,
    RetraceRecentJointStates,
)
from semantic_digital_twin.datastructures.joint_trajectory import (
    JointTrajectory,
    JointTrajectoryPoint,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom

from .fixed_waypoint_path import FixedWaypointPath

# %% helpers


def _compile(world: World, *nodes: StatechartNode) -> StatechartExecutor:
    """
    :return: An executor that compiled a chart of the given nodes, ending once the
        first of them ended.
    """
    executor = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )
    statechart = Statechart(context=executor.context)
    for node in nodes:
        statechart.add_node(node=node)
    end = EndMotion()
    end.start_condition = nodes[0].is_terminated
    statechart.add_node(node=end)
    executor.compile(statechart=statechart)
    return executor


def _control_time_step() -> timedelta:
    """
    :return: How long one control cycle of the executors :func:`_compile` builds lasts.
    """
    return MotionControl().qp_controller_config.control_time_step


def _stopped_then(
    monitor: StatechartNode, monitored_node: StatechartNode, then: StatechartNode
) -> TryInOrder:
    """
    :return: The monitored node, stopped once the monitor observes True, and the node
        that runs once it was stopped.
    """
    return TryInOrder(
        nodes=[StoppedWhenTrue(monitor=monitor, monitored_node=monitored_node), then]
    )


def _degrees_of_freedom(world: World) -> list[DegreeOfFreedom]:
    """
    :return: The degree of freedom of each connection of `world`, in their order.
    """
    return [connection.raw_dof for connection in world.connections]


# %% retracing the recent joint states


def _corner_path(world: World) -> FixedWaypointPath:
    """
    :return: A path of both degrees of freedom of the world around a corner.
    """
    return FixedWaypointPath(
        degrees_of_freedom=_degrees_of_freedom(world),
        waypoints=[np.array([0.4, 0.0]), np.array([0.4, 0.4])],
    )


def _positions_per_control_cycle(
    executor: StatechartExecutor, path: HasDegreesOfFreedomParameter
) -> list[np.ndarray]:
    """
    :return: The positions of the path's degrees of freedom before the first and after every
        control cycle until the motion ends.
    """
    visited = [path.degree_of_freedom_positions]
    while not executor.statechart.is_ended():
        executor.tick()
        visited.append(path.degree_of_freedom_positions)
    return visited


def test_recent_joint_states_keep_the_positions_of_the_last_control_cycles(
    prismatic_bot2: World,
) -> None:
    """
    The recorder holds the positions of exactly its last control cycles, in order.
    """
    path = _corner_path(prismatic_bot2)
    recorder = RecentJointStates(
        degrees_of_freedom=path.degrees_of_freedom,
        remembered_duration=10 * _control_time_step(),
    )
    motion = Parallel(nodes=[path, recorder], minimum_success=1)
    motion.success_condition = motion.observes_true
    visited = _positions_per_control_cycle(_compile(prismatic_bot2, motion), path)

    cycles = recorder.remembered_control_cycles
    assert len(recorder.trajectory.points) == cycles
    assert any(
        np.array_equal(
            recorder.trajectory.positions, np.array(visited[end - cycles : end])
        )
        for end in range(cycles, len(visited) + 1)
    )


def test_retrace_follows_the_recent_joint_states_back(prismatic_bot2: World) -> None:
    """
    Retracing stays on the recorded path around a corner and ends at its oldest state.
    """
    path = _corner_path(prismatic_bot2)
    recorder = RecentJointStates(
        degrees_of_freedom=path.degrees_of_freedom,
        remembered_duration=1000 * _control_time_step(),
    )
    retrace = RetraceRecentJointStates(recent_joint_states=recorder)
    trip = CountTicks(ticks=25, name="trip")
    goal = _stopped_then(
        trip, Parallel(nodes=[path, recorder], minimum_success=1), retrace
    )
    executor = _compile(prismatic_bot2, goal)
    for _ in range(trip.ticks + 2):
        if retrace.life_cycle_state != LifeCycleValue.NOT_STARTED:
            break
        executor.tick()
    assert retrace.life_cycle_state == LifeCycleValue.RUNNING
    recorded = retrace.plan_waypoints().positions
    retraced = np.array(_positions_per_control_cycle(executor, path))

    distance_to_recorded_path = [
        np.min(np.max(np.abs(recorded - positions), axis=1)) for positions in retraced
    ]
    distances_to_corner = np.max(np.abs(recorded - path.waypoints[0]), axis=1)
    assert np.min(distances_to_corner) <= path.waypoint_threshold
    assert distances_to_corner[0] > path.waypoint_threshold
    assert max(distance_to_recorded_path) <= retrace.waypoint_threshold
    assert retraced[-1] == pytest.approx(
        recorder.trajectory.points[0].positions, abs=retrace.threshold
    )


def test_recent_joint_states_time_their_positions_across_a_pause(
    prismatic_bot2: World,
) -> None:
    """
    A recorder paused after it started records nothing while paused, and the time of
    each recorded point still is the time its positions were held.
    """
    recorder = RecentJointStates(degrees_of_freedom=_degrees_of_freedom(prismatic_bot2))
    hold = CountTicks(ticks=5, name="hold")
    executor = _compile(
        prismatic_bot2, PausedUntilTrue(monitor=hold, monitored_node=recorder)
    )
    for _ in range(hold.ticks + 3):
        executor.tick()

    tick_duration = executor.context.require_tick_duration()
    gaps = np.diff(recorder.trajectory.times)
    assert recorder.trajectory.times[-1] == pytest.approx(executor.time)
    assert gaps[0] > tick_duration
    assert gaps[1:] == pytest.approx(tick_duration)


def test_recent_trajectory_drops_positions_held_before_the_remembered_duration(
    prismatic_bot2: World,
) -> None:
    """
    Only the positions held within the remembered duration before the latest ones are
    recent, however many control cycles the recorder holds.
    """
    recorder = RecentJointStates(
        degrees_of_freedom=_degrees_of_freedom(prismatic_bot2),
        remembered_duration=timedelta(seconds=1),
    )
    recorder.trajectory = JointTrajectory(
        degrees_of_freedom=recorder.degrees_of_freedom
    )
    for time in [0.0, 0.5, 5.0, 5.5]:
        recorder.trajectory.append(
            point=JointTrajectoryPoint(time=time, positions=np.zeros(2))
        )

    assert np.array_equal(recorder.recent_trajectory.times, [5.0, 5.5])


def test_recent_joint_states_remember_the_control_cycles_of_their_duration(
    prismatic_bot2: World,
) -> None:
    """
    A remembered duration covers as many control cycles as fit into it.
    """
    recorder = RecentJointStates(
        degrees_of_freedom=_degrees_of_freedom(prismatic_bot2),
        remembered_duration=7 * _control_time_step(),
    )
    _compile(prismatic_bot2, recorder)

    assert recorder.remembered_control_cycles == 7


# %% waypoint paths


def test_waypoint_path_passes_every_waypoint(prismatic_bot2: World) -> None:
    """
    A waypoint path comes close to every waypoint and reaches the last one.
    """
    waypoints = [np.array([0.4, 0.0]), np.array([0.4, 0.4]), np.array([0.0, 0.4])]
    path = FixedWaypointPath(
        degrees_of_freedom=_degrees_of_freedom(prismatic_bot2), waypoints=waypoints
    )
    path.success_condition = path.observes_true
    visited = _positions_per_control_cycle(_compile(prismatic_bot2, path), path)

    closest_approach = [
        np.min(np.max(np.abs(np.array(visited) - waypoint), axis=1))
        for waypoint in waypoints
    ]
    assert path.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert all(
        distance <= path.waypoint_threshold for distance in closest_approach[:-1]
    )
    assert closest_approach[-1] <= path.threshold


def test_waypoint_path_skips_waypoints_already_reached(prismatic_bot2: World) -> None:
    """
    Waypoints the joints already hold, such as those of a standstill, cost no control
    cycles: the joints head for the first waypoint they do not hold right away.
    """
    standstill = [np.zeros(2)] * 50
    path = FixedWaypointPath(
        degrees_of_freedom=_degrees_of_freedom(prismatic_bot2),
        waypoints=[*standstill, np.array([0.4, 0.4])],
    )
    path.success_condition = path.observes_true
    executor = _compile(prismatic_bot2, path)
    executor.tick()
    executor.tick()

    assert not np.array_equal(path.degree_of_freedom_positions, standstill[0])


def test_waypoint_path_plans_from_where_it_starts(prismatic_bot2: World) -> None:
    """
    A waypoint path plans from where the joints are once it starts.
    """
    connections = list(prismatic_bot2.connections)
    first_motion = JointPositionList(
        goal_state=JointState.from_lists(connections=connections, targets=[0.3, -0.2]),
        name="first",
    )
    path = FixedWaypointPath(
        degrees_of_freedom=_degrees_of_freedom(prismatic_bot2), waypoints=[np.zeros(2)]
    )
    sequence = Sequence(nodes=[first_motion, path])
    _compile(prismatic_bot2, sequence).tick_until_end(timeout=500)

    assert path.planned_from == pytest.approx([0.3, -0.2], abs=first_motion.threshold)


# %% error


def test_the_error_adds_the_remaining_path_length_to_the_distance_to_the_aimed_waypoint(
    prismatic_bot2: World,
) -> None:
    """
    The error is the largest distance of a degree of freedom to the waypoint aimed at,
    plus the largest distance of one between each two later waypoints.
    """
    waypoints = [np.array([0.2, 0.03]), np.array([0.2, 0.13])]
    path = FixedWaypointPath(
        degrees_of_freedom=_degrees_of_freedom(prismatic_bot2), waypoints=waypoints
    )
    _compile(prismatic_bot2, path)

    error_to_aimed = np.max(np.abs(waypoints[0] - path.degree_of_freedom_positions))
    remaining_path_length = np.max(np.abs(waypoints[1] - waypoints[0]))
    assert path.error_signal.evaluate()[0] == pytest.approx(
        error_to_aimed + remaining_path_length
    )
