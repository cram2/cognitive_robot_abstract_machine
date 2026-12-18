"""
Nodes that overwrite the state of the world, such as the seed configuration or the
odometry of a mobile base.
"""

from __future__ import annotations

from dataclasses import field, dataclass
from typing_extensions import Self

import krrood.symbolic_math.symbolic_math as sm
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world_description.connections import (
    OmniDrive,
)
from semantic_digital_twin.world_description.world_entity import Connection
from cramph.node import SucceedsOnObservingTrue
from giskardpy.motion_statechart.exceptions import UnexpectedWorldEntityCountError
from giskardpy.motion_statechart.tasks.drive_tasks import MobileBasePoseGoal
from giskardpy.motion_statechart.graph_node import MotionStatechartNode
from cramph.node import NodeArtifacts
from cramph.world_access import WorldAccess
from giskardpy.motion_statechart.tasks.joint_tasks import JointState


@dataclass(eq=False, repr=False, kw_only=True)
class SetSeedConfiguration(MotionStatechartNode, SucceedsOnObservingTrue):
    """
    Overwrite the configuration of the world to allow starting the planning from a
    different state.

    CAUTION! don't use this to overwrite the robot's state outside standalone mode!
    :param seed_configuration: maps joint name to float
    :param group_name: if joint names are not unique, it will search in this group for
        matches.
    """

    seed_configuration: JointState

    def build_artifacts(self) -> NodeArtifacts:
        """
        Applying the configuration is what this node is for and it cannot fail, so it
        counts as succeeded from the moment it runs.
        """
        return NodeArtifacts(observation=sm.Scalar.const_true())

    def on_start(self) -> None:
        """
        Applies :attr:`seed_configuration` to the world.
        """
        self.seed_configuration.apply_to(world=self.context.world)


@dataclass(eq=False, repr=False, kw_only=True)
class SetOdometry(MotionStatechartNode, SucceedsOnObservingTrue, MobileBasePoseGoal):
    """
    Sets the odometry of the robot to the given pose.
    """

    base_pose: HomogeneousTransformationMatrix3Dimensional
    """
    The pose of the robot base.
    """

    odom_connection: OmniDrive | None = None
    """
    The odometry connection to use.

    If it is None and there is only one drive in the world, it will be used.
    """

    _odom_joints: tuple[type[Connection], ...] = field(default=(OmniDrive,), init=False)
    """
    The kinds of drive searched for when :attr:`odom_connection` is None.
    """

    @classmethod
    def moving_base_of(
        cls,
        *,
        robot: AbstractRobot,
        goal_pose: Pose3Dimensional,
        position_threshold: float,
        orientation_threshold: float,
    ) -> Self:
        """
        Differs from :meth:`MobileBasePoseGoal.moving_base_of` in setting the odometry
        of the drive attaching `robot` to its parent, which puts the base exactly at
        `goal_pose` at once, so the thresholds are ignored.
        """
        return cls(
            base_pose=goal_pose.to_coordinate_change(),
            odom_connection=robot.root.parent_connection,
        )

    def build_artifacts(self) -> NodeArtifacts:
        self.odom_connection = self._current_odom_connection()
        return NodeArtifacts(observation=sm.Scalar.const_true())

    def compute_world_access(self) -> WorldAccess:
        """
        :return: What :meth:`~cramph.node.StatechartNode.compute_world_access`
            returns, with the degrees of freedom of the drive it sets moved.
        """
        return (
            super()
            .compute_world_access()
            .union_with(
                other=WorldAccess(
                    moved_degrees_of_freedom=frozenset(self.odom_connection.dofs)
                )
            )
        )

    def _current_odom_connection(self) -> OmniDrive:
        """
        The drive that moves the body this node sets the odometry of, as the world holds
        it now.

        A drive given at construction time is re-read from its child body, because a
        world model change between then and now (re-parenting the body onto a carrier,
        say) replaces the connection object while keeping the body.

        :return: The drive to write the odometry into.
        """
        if self.odom_connection is not None:
            return self.odom_connection.child.parent_connection

        drive_connections = self.context.world.get_connections_by_type(
            connection_type=self._odom_joints
        )
        if len(drive_connections) != 1:
            raise UnexpectedWorldEntityCountError(
                node=self,
                expected_count=1,
                actual_count=len(drive_connections),
                entity_type=self._odom_joints,
            )
        return drive_connections[0]

    def on_start(self) -> None:
        """
        Sets the odometry connection so that the robot's base stands at
        :attr:`base_pose`.
        """
        parent_T_pose_ref = HomogeneousTransformationMatrix3Dimensional(
            self.context.world.compute_forward_kinematics_np(
                root=self.odom_connection.parent, tip=self.base_pose.reference_frame
            )
        )
        parent_T_pose = parent_T_pose_ref @ self.base_pose

        self.odom_connection.origin = parent_T_pose
