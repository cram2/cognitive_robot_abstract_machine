"""
Joint trajectories: the positions a fixed group of degrees of freedom held over time.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from typing_extensions import TYPE_CHECKING

from semantic_digital_twin.exceptions import (
    NonMonotonicTimeError,
    WrongWorldModelVersion,
)

if TYPE_CHECKING:
    from semantic_digital_twin.world_description.degree_of_freedom import (
        DegreeOfFreedom,
    )

# %% points of a joint trajectory


@dataclass(kw_only=True)
class JointTrajectoryPoint:
    """
    The positions the degrees of freedom of a :class:`JointTrajectory` held at one time.
    """

    time: float
    """
    When the positions were held, in seconds on the clock that times the trajectory.
    """

    positions: np.ndarray
    """
    One position per degree of freedom of the trajectory, in their order, each in its
    own unit.
    """


# %% joint trajectories


@dataclass(kw_only=True)
class JointTrajectory:
    """
    The positions a fixed group of degrees of freedom held over time, the earliest
    first.

    .. note:: The points need not be evenly spaced in time: a gap between two points is
        a time nothing was recorded in.
    """

    degrees_of_freedom: list[DegreeOfFreedom]
    """
    The degrees of freedom whose positions the points hold.
    """

    points: deque[JointTrajectoryPoint] = field(default_factory=deque)
    """
    The points of the trajectory, ordered by strictly increasing time.

    A bounded deque drops the earliest point when it is full.
    """

    world_model_version: int = field(init=False)
    """
    The version of the world model the degrees of freedom belonged to when this
    trajectory was created; the trajectory is only valid for that version.
    """

    def __post_init__(self) -> None:
        """
        Take the current version of the world model as the one this trajectory is valid
        for.
        """
        self.world_model_version = self._current_world_model_version

    @property
    def _current_world_model_version(self) -> int:
        """
        The version the model of the world of the degrees of freedom has now.
        """
        return self.degrees_of_freedom[0]._world.get_world_model_manager().version

    def _raise_if_world_model_changed(self) -> None:
        """
        :raises WrongWorldModelVersion: If the world model changed since this trajectory
            was created.
        """
        if self._current_world_model_version != self.world_model_version:
            raise WrongWorldModelVersion(
                expected_version=self.world_model_version,
                actual_version=self._current_world_model_version,
            )

    def append(self, *, point: JointTrajectoryPoint) -> None:
        """
        Add `point` as the latest point of this trajectory.

        :raises NonMonotonicTimeError: If `point` is not later than the latest point.
        :raises WrongWorldModelVersion: If the world model changed since this trajectory
            was created.
        """
        self._raise_if_world_model_changed()
        if self.points and point.time <= self.points[-1].time:
            raise NonMonotonicTimeError(
                last_time=self.points[-1].time, attempted_time=point.time
            )
        self.points.append(point)

    @property
    def times(self) -> np.ndarray:
        """
        The time of every point, the earliest first.
        """
        return np.array([point.time for point in self.points])

    @property
    def positions(self) -> np.ndarray:
        """
        The positions of every point, one row per point and one column per degree of
        freedom.
        """
        return np.array([point.positions for point in self.points]).reshape(
            len(self.points), len(self.degrees_of_freedom)
        )

    def cropped(self, *, start_time: float) -> JointTrajectory:
        """
        :return: A new trajectory of the points of this one held at or after
            `start_time`.
        :raises WrongWorldModelVersion: If the world model changed since this trajectory
            was created.
        """
        self._raise_if_world_model_changed()
        return JointTrajectory(
            degrees_of_freedom=self.degrees_of_freedom,
            points=deque(point for point in self.points if point.time >= start_time),
        )

    def time_reversed(self) -> JointTrajectory:
        """
        :return: A new trajectory through the points of this one from the latest to the
            earliest, each timed by how long before the latest point it was held.
        :raises WrongWorldModelVersion: If the world model changed since this trajectory
            was created.
        """
        self._raise_if_world_model_changed()
        latest_time = self.points[-1].time
        return JointTrajectory(
            degrees_of_freedom=self.degrees_of_freedom,
            points=deque(
                JointTrajectoryPoint(
                    time=latest_time - point.time, positions=point.positions
                )
                for point in reversed(self.points)
            ),
        )
