"""
Tasks that act on joints directly: moving them to goal positions, along waypoints, and
limiting their velocity.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field

import krrood.symbolic_math.symbolic_math as sm
import numpy as np
from giskardpy.motion_statechart.weights import DefaultWeights, VelocityScale
from giskardpy.motion_statechart.exceptions import EmptyGoalStateError
from giskardpy.motion_statechart.graph_node import MotionNodeArtifacts, Task
from giskardpy.motion_statechart.graph_node import ConvergingTask
from giskardpy.motion_statechart.monitors.joint_monitors import RecentJointStates
from giskardpy.motion_statechart.mixins import (
    HasConnectionsParameter,
    HasCruiseVelocityParameter,
    HasMaxJointVelocityParameter,
    HasGoalStateParameter,
)
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.joint_trajectory import (
    JointTrajectory,
    JointTrajectoryPoint,
)
from semantic_digital_twin.world_description.connections import (
    ScrewAxisConnection,
    ActiveConnection1DOF,
)


@dataclass(eq=False, repr=False, kw_only=True)
class JointPositionList(
    ConvergingTask, HasGoalStateParameter, HasCruiseVelocityParameter
):
    """
    Moves the robot to a given joint position.

    Its error is the largest joint position error, in rad or m.
    """

    cruise_velocity: float = 2.0
    """
    How fast the joints approach the goal, in rad/s or m/s; not strictly enforced.

    A joint never moves faster than its velocity limit.
    """

    def build_artifacts(self) -> MotionNodeArtifacts:
        """
        Build one equality constraint per joint of the goal state.

        :return: The artifacts of this task, whose error is the largest absolute joint
            position error, so the task succeeds only once every joint is within the
            threshold.
        """
        if len(self.goal_state) == 0:
            raise EmptyGoalStateError(node=self)

        artifacts = MotionNodeArtifacts()
        errors = []
        for connection, target in self.goal_state.items():
            current = connection.dof.variables.position
            target = self.apply_limits_to_target(target=target, connection=connection)
            if (
                isinstance(connection, ScrewAxisConnection)
                and connection.behaves_like_a_revolute_connection
            ) and not connection.dof.has_position_limits():
                error = sm.shortest_angular_distance(current, target)
            else:
                error = target - current
            artifacts.constraints.add_equality_constraint(
                name=str(connection.name),
                cruise_velocity=self.cruise_velocity,
                velocity_scale=min(
                    connection.dof.limits.upper.velocity, VelocityScale.JOINT
                ),
                equality_bound=error,
                quadratic_weight=self.weight,
                task_expression=current,
            )
            errors.append(sm.abs(error))
        artifacts.error = self.combined_error(absolute_errors=sm.Vector(errors))
        return artifacts

    def combined_error(self, *, absolute_errors: sm.Vector) -> sm.Scalar:
        """
        :param absolute_errors: The absolute position error of each connection of
            :attr:`goal_state`, in its order.
        :return: The error of this task: the largest of `absolute_errors`, in rad or m.
        """
        return sm.max(absolute_errors)

    def apply_limits_to_target(
        self, *, target: float, connection: ActiveConnection1DOF
    ) -> sm.Scalar:
        ul_pos = connection.dof.limits.upper.position
        ll_pos = connection.dof.limits.lower.position
        if ll_pos is not None:
            target = sm.limit(target, ll_pos, ul_pos)
        return target


@dataclass(eq=False, repr=False, kw_only=True)
class JointVelocityLimit(Task, HasMaxJointVelocityParameter, HasConnectionsParameter):
    """
    Limits the velocity of a set of joints to a maximum value.

    Unlike a cruise velocity, which sets how fast a goal is approached, the limit holds
    whatever moves the joints.
    """

    max_joint_velocity: float = 0.1
    """
    Never None, as capping the joints is what this task is for.
    """

    weight: float = DefaultWeights.WEIGHT_ABOVE_COLLISION_AVOIDANCE
    """
    Optimization weight determining how strongly the velocity limit is enforced.

    A velocity limit is a physical constraint like a joint limit, so it is weighted
    above collision avoidance, unlike goal tasks such as :class:`JointPositionList`.
    """

    def build_artifacts(self) -> MotionNodeArtifacts:
        """
        :return: Artifacts keeping the velocity of every connection within
            :attr:`max_joint_velocity`, and observing whether all of them are.
        """
        artifacts = MotionNodeArtifacts()
        velocities = []
        for connection in self.connections:
            position = connection.dof.variables.position
            artifacts.constraints.add_velocity_constraint(
                upper_velocity_limit=self.max_joint_velocity,
                lower_velocity_limit=-self.max_joint_velocity,
                quadratic_weight=self.weight,
                task_expression=position,
                velocity_scale=connection.dof.limits.upper.velocity,
                name=str(connection.name),
            )
            velocities.append(connection.dof.variables.velocity)
        artifacts.observation = sm.logic_all(
            sm.abs(sm.Vector(velocities)) <= self.max_joint_velocity
        )
        return artifacts


# %% paths planned at runtime


@dataclass(eq=False, repr=False, kw_only=True)
class JointWaypointPath(JointPositionList, HasConnectionsParameter, ABC):
    """
    Moves a group of connections through waypoints planned once the task starts, from
    wherever they are then.

    Its error is the distance still to cover along them, each connection measured in
    multiples of its goal threshold, so rad and m never add up.
    """

    goal_angle_threshold: float = 0.01
    """
    Position error in rad at or below which a revolute or helical connection has reached
    the last waypoint.
    """

    goal_distance_threshold: float = 0.01
    """
    Position error in m at or below which a prismatic connection has reached the last
    waypoint.
    """

    waypoint_angle_threshold: float = 0.05
    """
    Position error in rad at or below which a revolute or helical connection has passed
    a waypoint before the last one.
    """

    waypoint_distance_threshold: float = 0.05
    """
    Position error in m at or below which a prismatic connection has passed a waypoint
    before the last one.
    """

    threshold: float = field(init=False, default=1.0)
    """
    The error is in multiples of each connection's goal threshold, so the last waypoint
    is reached once it is at most 1.
    """

    _goal_thresholds: np.ndarray = field(init=False, repr=False)
    """
    The goal threshold of each of :attr:`connections`, in its order.
    """

    _waypoint_thresholds: np.ndarray = field(init=False, repr=False)
    """
    The waypoint threshold of each of :attr:`connections`, in its order.
    """

    goal_state: JointState = field(init=False)
    """
    The waypoint currently aimed at, whose targets are set while the task runs.
    """

    _goal: sm.Vector = field(init=False, repr=False)
    """
    The positions of the waypoint currently aimed at.
    """

    _remaining_path_length: sm.FloatVariable = field(init=False, repr=False)
    """
    The length of the path behind the waypoint currently aimed at, in multiples of the
    goal thresholds.
    """

    _waypoints: JointTrajectory = field(init=False, repr=False)
    """
    The waypoints planned when the task started, without those it skips.
    """

    _remaining_path_lengths: np.ndarray = field(
        init=False, default_factory=lambda: np.zeros(0), repr=False
    )
    """
    For each of :attr:`_waypoints`, the length of the path behind it, in multiples of
    the goal thresholds.
    """

    _aimed_waypoint_index: int = field(init=False, default=0, repr=False)
    """
    Index of the waypoint currently aimed at.
    """

    @abstractmethod
    def plan_waypoints(self) -> JointTrajectory:
        """
        Plan the path from the positions the connections are at now.

        :return: At least one waypoint of :attr:`connections`; the last one is the goal.
        """

    def set_up(self) -> None:
        """
        Differs from :meth:`~cramph.node.StatechartNode.set_up` in taking the threshold
        of each connection and in creating and registering the variables of the waypoint
        aimed at and of the remaining path length.
        """
        self._goal_thresholds = self._thresholds_per_connection(
            angle=self.goal_angle_threshold, distance=self.goal_distance_threshold
        )
        self._waypoint_thresholds = self._thresholds_per_connection(
            angle=self.waypoint_angle_threshold,
            distance=self.waypoint_distance_threshold,
        )
        self._goal = sm.Vector(
            [
                sm.FloatVariable(name=f"{self._node_id}/goal/{connection.name}")
                for connection in self.connections
            ]
        )
        self._remaining_path_length = sm.FloatVariable(
            name=f"{self._node_id}/remaining_path_length"
        )
        self.context.float_variable_data.register_expression(expression=self._goal)
        self.context.float_variable_data.register_expression(
            expression=self._remaining_path_length
        )

    def _thresholds_per_connection(
        self, *, angle: float, distance: float
    ) -> np.ndarray:
        """
        :return: For each of :attr:`connections`, in its order, `distance` if it is
            prismatic and `angle` otherwise.
        """
        return np.array(
            [
                (
                    distance
                    if isinstance(connection, ScrewAxisConnection)
                    and connection.behaves_like_a_prismatic_connection
                    else angle
                )
                for connection in self.connections
            ]
        )

    def combined_error(self, *, absolute_errors: sm.Vector) -> sm.Scalar:
        """
        Differs from :meth:`JointPositionList.combined_error` in measuring each error in
        multiples of the goal threshold of its connection.
        """
        return sm.max(absolute_errors / self._goal_thresholds)

    def build_artifacts(self) -> MotionNodeArtifacts:
        """
        Differs from :meth:`JointPositionList.build_artifacts` in aiming at the waypoint
        variables and adding the remaining path length to the error.
        """
        self.goal_state = JointState.from_lists(
            connections=self.connections,
            targets=[self._goal[index] for index in range(len(self.connections))],
        )
        artifacts = super().build_artifacts()
        artifacts.error = artifacts.error + self._remaining_path_length
        return artifacts

    def on_start(self) -> None:
        """
        Differs from :meth:`~cramph.node.StatechartNode.on_start` in planning the
        waypoints and aiming at the first one.
        """
        self._waypoints = self._spaced_waypoints(waypoints=self.plan_waypoints())
        positions = self._waypoints.positions
        segment_lengths = np.max(
            np.abs(np.diff(positions, axis=0)) / self._goal_thresholds, axis=1
        )
        self._remaining_path_lengths = np.append(
            np.cumsum(segment_lengths[::-1])[::-1], 0.0
        )
        self._aimed_waypoint_index = 0
        self._aim_at_waypoint()

    def _spaced_waypoints(self, *, waypoints: JointTrajectory) -> JointTrajectory:
        """
        :return: `waypoints` without each one before the last that is passed at the
            waypoint kept before it, so rarely more than one is passed per control
            cycle.
        """
        kept = deque([waypoints.points[0]])
        for point in list(waypoints.points)[1:-1]:
            if not self._passes(positions=kept[-1].positions, waypoint=point):
                kept.append(point)
        if len(waypoints.points) > 1:
            kept.append(waypoints.points[-1])
        return JointTrajectory(connections=waypoints.connections, points=kept)

    def on_tick(self) -> None:
        """
        Differs from :meth:`~cramph.node.StatechartNode.on_tick` in aiming at the next
        waypoint once the one aimed at is passed, at most one per control cycle.
        """
        if self._aimed_waypoint_index == len(self._waypoints.points) - 1:
            return
        if not self._passes(
            positions=self.connection_positions,
            waypoint=self._waypoints.points[self._aimed_waypoint_index],
        ):
            return
        self._aimed_waypoint_index += 1
        self._aim_at_waypoint()

    def _passes(self, *, positions: np.ndarray, waypoint: JointTrajectoryPoint) -> bool:
        """
        :return: Whether every connection at `positions` is within its waypoint
            threshold of `waypoint`.
        """
        return bool(
            np.all(np.abs(positions - waypoint.positions) <= self._waypoint_thresholds)
        )

    def _aim_at_waypoint(self) -> None:
        """
        Set the goal to the waypoint currently aimed at and the remaining path length to
        the length of the path behind it.
        """
        self.context.float_variable_data.set_value(
            expression=self._goal,
            value=self._waypoints.points[self._aimed_waypoint_index].positions,
        )
        self.context.float_variable_data.set_value(
            expression=self._remaining_path_length,
            value=self._remaining_path_lengths[self._aimed_waypoint_index],
        )


@dataclass(eq=False, repr=False, kw_only=True)
class RetraceRecentJointStates(JointWaypointPath):
    """
    Moves the connections :attr:`recent_joint_states` watches back through its
    :attr:`~RecentJointStates.recent_trajectory`, the latest positions first.

    .. note:: Unlike :class:`JointWaypointPath`, it takes no :attr:`connections`: they
        are those :attr:`recent_joint_states` watches.
    """

    recent_joint_states: RecentJointStates
    """
    The monitor that recorded the positions retraced.
    """

    connections: list[ActiveConnection1DOF] = field(init=False)
    """
    The connections :attr:`recent_joint_states` watches.
    """

    def __post_init__(self) -> None:
        """
        Take the connections from :attr:`recent_joint_states`.
        """
        self.connections = self.recent_joint_states.connections
        super().__post_init__()

    def plan_waypoints(self) -> JointTrajectory:
        return self.recent_joint_states.recent_trajectory.time_reversed()
