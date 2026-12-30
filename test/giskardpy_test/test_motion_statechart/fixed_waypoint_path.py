"""
A mimic of a planner of joint waypoint paths, for the tests of the paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from giskardpy.motion_statechart.tasks.joint_tasks import JointWaypointPath
from semantic_digital_twin.datastructures.joint_trajectory import (
    JointTrajectory,
    JointTrajectoryPoint,
)

# %% mimic of a runtime planner


@dataclass(eq=False, repr=False, kw_only=True)
class FixedWaypointPath(JointWaypointPath):
    """
    A waypoint path whose planner always returns the same waypoints, and remembers where
    the degrees of freedom were when it was asked to plan.
    """

    waypoints: list[np.ndarray]
    """
    The waypoints returned on every planning request.
    """

    planned_from: np.ndarray | None = field(init=False, default=None)
    """
    The positions of the degrees of freedom when the path was planned.
    """

    def plan_waypoints(self) -> JointTrajectory:
        self.planned_from = self.degree_of_freedom_positions
        waypoints = JointTrajectory(degrees_of_freedom=self.degrees_of_freedom)
        for index, positions in enumerate(self.waypoints):
            waypoints.append(
                point=JointTrajectoryPoint(time=float(index), positions=positions)
            )
        return waypoints
