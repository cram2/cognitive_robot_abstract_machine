"""
Tests of joint trajectories: recording timed positions, cropping and reversing them.
"""

from __future__ import annotations

import numpy as np
import pytest

from semantic_digital_twin.datastructures.joint_trajectory import (
    JointTrajectory,
    JointTrajectoryPoint,
)
from semantic_digital_twin.exceptions import (
    NonMonotonicTimeError,
    WrongWorldModelVersion,
)
from semantic_digital_twin.world import World

# %% helpers


def _trajectory(world: World, times: list[float]) -> JointTrajectory:
    """
    :return: A trajectory of the degree of freedom of `world` that holds the position
        `time` at each of `times`.
    """
    trajectory = JointTrajectory(degrees_of_freedom=list(world.degrees_of_freedom))
    for time in times:
        trajectory.append(
            point=JointTrajectoryPoint(time=time, positions=np.array([time]))
        )
    return trajectory


# %% recording


def test_a_point_not_later_than_the_latest_is_rejected(mini_world: World) -> None:
    """
    Points are recorded in strictly increasing time.
    """
    trajectory = _trajectory(mini_world, [0.0, 1.0])

    with pytest.raises(NonMonotonicTimeError):
        trajectory.append(
            point=JointTrajectoryPoint(time=1.0, positions=np.array([0.0]))
        )


def test_a_trajectory_is_valid_for_the_world_model_it_was_created_in(
    mini_world: World,
) -> None:
    """
    A trajectory carries the version of the world model it was created in.
    """
    trajectory = _trajectory(mini_world, [0.0])

    assert (
        trajectory.world_model_version == mini_world.get_world_model_manager().version
    )


def test_a_point_after_a_world_model_change_is_rejected(mini_world: World) -> None:
    """
    Points are only recorded while the world model is the one the trajectory was created
    in.
    """
    trajectory = _trajectory(mini_world, [0.0])
    mini_world._notify_model_change()

    with pytest.raises(WrongWorldModelVersion):
        trajectory.append(
            point=JointTrajectoryPoint(time=1.0, positions=np.array([0.0]))
        )


def test_positions_hold_one_row_per_point(mini_world: World) -> None:
    """
    The positions are a matrix of points by degrees of freedom.
    """
    trajectory = _trajectory(mini_world, [0.0, 0.5, 2.0])

    assert np.array_equal(trajectory.positions, np.array([[0.0], [0.5], [2.0]]))


# %% cropping and reversing


def test_cropping_keeps_the_points_from_the_start_time_on(mini_world: World) -> None:
    """
    Cropping drops exactly the points held before the start time.
    """
    trajectory = _trajectory(mini_world, [0.0, 0.5, 2.0, 3.0])

    assert np.array_equal(trajectory.cropped(start_time=0.5).times, [0.5, 2.0, 3.0])


def test_reversing_times_each_point_by_how_long_before_the_latest_it_was_held(
    mini_world: World,
) -> None:
    """
    Reversing runs from the latest to the earliest point with increasing times.
    """
    trajectory = _trajectory(mini_world, [0.0, 0.5, 2.0])

    reversed_trajectory = trajectory.time_reversed()

    assert np.array_equal(reversed_trajectory.times, [0.0, 1.5, 2.0])
    assert np.array_equal(reversed_trajectory.positions, [[2.0], [0.5], [0.0]])
