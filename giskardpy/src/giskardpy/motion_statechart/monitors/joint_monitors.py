"""
Monitors of the positions of joints.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import timedelta

import krrood.symbolic_math.symbolic_math as sm
from semantic_digital_twin.world_description.connections import (
    ScrewAxisConnection,
    ActiveConnection1DOF,
)
from cramph.data_types import ObservationStateValue
from cramph.node import EndedByOwner
from giskardpy.motion_statechart.graph_node import MotionStatechartNode
from giskardpy.motion_statechart.mixins import (
    HasDegreesOfFreedomParameter,
    HasThresholdParameter,
)
from cramph.node import NodeArtifacts
from semantic_digital_twin.datastructures.joint_trajectory import (
    JointTrajectory,
    JointTrajectoryPoint,
)

# %% joint monitors


@dataclass(eq=False, repr=False, kw_only=True)
class JointPositionReached(MotionStatechartNode, EndedByOwner, HasThresholdParameter):
    """
    Monitors if a joint position is reached within a certain threshold.
    """

    connection: ActiveConnection1DOF
    """
    Monitored joint connection.
    """

    position: float
    """
    Target position to monitor.
    """

    def build_artifacts(self) -> NodeArtifacts:
        """
        :return: The observation that the connection is within the threshold of the
            target position, measured along the shortest angle for a revolute connection
            without position limits.
        """
        current = self.connection.dof.variables.position
        if (
            isinstance(self.connection, ScrewAxisConnection)
            and self.connection.behaves_like_a_revolute_connection
        ) and not self.connection.dof.has_position_limits():
            error = sm.shortest_angular_distance(current, self.position)
        else:
            error = self.position - current
        return NodeArtifacts(observation=sm.abs(error) < self.threshold)


# %% recent joint states


@dataclass(eq=False, repr=False, kw_only=True)
class RecentJointStates(
    MotionStatechartNode, EndedByOwner, HasDegreesOfFreedomParameter
):
    """
    Records the positions the degrees of freedom hold in every control cycle it runs in,
    timed by the tick, so a pause shows as a gap in time; observes False throughout.
    """

    remembered_duration: timedelta = timedelta(seconds=10)
    """
    How far back before the latest recorded positions they are remembered.
    """

    trajectory: JointTrajectory = field(init=False)
    """
    The positions recorded since the last start, at most
    :attr:`remembered_control_cycles` of them.
    """

    def on_start(self) -> None:
        """
        Differs from :meth:`~cramph.node.StatechartNode.on_start` in dropping what was
        recorded before and recording the positions the degrees of freedom start at.
        """
        self.trajectory = JointTrajectory(
            degrees_of_freedom=self.degrees_of_freedom,
            points=deque(maxlen=self.remembered_control_cycles),
        )
        self.trajectory.append(point=self._current_point)

    @property
    def remembered_control_cycles(self) -> int:
        """
        How many control cycles :attr:`remembered_duration` covers, at least the one the
        degrees of freedom start at.
        """
        return max(
            1,
            round(
                self.remembered_duration.total_seconds()
                / self.context.require_tick_duration()
            ),
        )

    @property
    def _current_point(self) -> JointTrajectoryPoint:
        """
        The positions the degrees of freedom hold now, timed by the current tick.
        """
        return JointTrajectoryPoint(
            time=self.context.tick_count * self.context.require_tick_duration(),
            positions=self.degree_of_freedom_positions,
        )

    @property
    def recent_trajectory(self) -> JointTrajectory:
        """
        The recorded positions held within :attr:`remembered_duration` before the latest
        ones.
        """
        return self.trajectory.cropped(
            start_time=self.trajectory.points[-1].time
            - self.remembered_duration.total_seconds()
        )

    def on_tick(self) -> ObservationStateValue:
        """
        Differs from :meth:`~cramph.node.StatechartNode.on_tick` in recording the
        positions of this control cycle, unless :meth:`on_start` already did.
        """
        point = self._current_point
        if point.time > self.trajectory.points[-1].time:
            self.trajectory.append(point=point)
        return ObservationStateValue.FALSE
