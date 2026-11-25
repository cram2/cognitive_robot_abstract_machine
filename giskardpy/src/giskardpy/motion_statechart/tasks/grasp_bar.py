"""
A task that grasps a bar anywhere along its length.
"""

from __future__ import annotations

from dataclasses import dataclass

from giskardpy.motion_statechart.weights import DefaultWeights
from giskardpy.motion_statechart.graph_node import MotionNodeArtifacts, ConvergingTask
from giskardpy.motion_statechart.mixins import (
    HasCruiseLinearVelocityParameter,
    HasCruiseAngularVelocityParameter,
    HasKinematicChainParameter,
)
from krrood_spatial_math.spatial_types import Point3Dimensional, Vector3Dimensional


@dataclass(eq=False, repr=False, kw_only=True)
class GraspBar(
    ConvergingTask,
    HasKinematicChainParameter,
    HasCruiseLinearVelocityParameter,
    HasCruiseAngularVelocityParameter,
):
    """
    Like a CartesianPose but with more freedom: the tip link is allowed to be at any
    point along the bar axis within ``bar_center +/- bar_length / 2``. Its error is the
    distance to the bar, in meters.

    It aligns ``tip_grasp_axis`` with ``bar_axis`` while allowing rotation around it.
    """

    tip_grasp_axis: Vector3Dimensional
    """
    Axis of the tip link that will be aligned with the bar axis.
    """

    bar_center: Point3Dimensional
    """
    Center of the bar to be grasped.
    """

    bar_axis: Vector3Dimensional
    """
    Alignment of the bar to be grasped.
    """

    bar_length: float
    """
    Length of the bar to be grasped.
    """

    weight: float = DefaultWeights.WEIGHT_ABOVE_COLLISION_AVOIDANCE
    """
    Priority weight relative to other tasks.
    """

    def build_artifacts(self) -> MotionNodeArtifacts:
        """
        Build motion constraints that pull the tip onto the bar.

        :return: The artifacts of this task, whose error is the distance between the tip
            and the bar segment.
        """
        artifacts = MotionNodeArtifacts()
        root_P_bar_center = self.context.world.transform(
            target_frame=self.kinematic_chain.root, spatial_object=self.bar_center
        )

        tip_V_tip_grasp_axis = self.context.world.transform(
            target_frame=self.kinematic_chain.tip, spatial_object=self.tip_grasp_axis
        )
        tip_V_tip_grasp_axis.scale(a=1)

        root_V_bar_axis = self.context.world.transform(
            target_frame=self.kinematic_chain.root, spatial_object=self.bar_axis
        )
        root_V_bar_axis.scale(a=1)

        root_T_tip = self.context.world.compose_forward_kinematics_expression(
            root=self.kinematic_chain.root, tip=self.kinematic_chain.tip
        )
        root_V_tip_normal = root_T_tip @ tip_V_tip_grasp_axis

        artifacts.geometry.add_vector_goal_constraints(
            frame_V_current=root_V_tip_normal,
            frame_V_goal=root_V_bar_axis,
            cruise_velocity=self.cruise_angular_velocity,
            quadratic_weight=self.weight,
        )

        root_P_tip = root_T_tip.position

        root_P_line_start = root_P_bar_center + root_V_bar_axis * self.bar_length / 2
        root_P_line_end = root_P_bar_center - root_V_bar_axis * self.bar_length / 2

        distance, nearest = root_P_tip.distance_to_line_segment(
            line_start=root_P_line_start, line_end=root_P_line_end
        )

        artifacts.geometry.add_point_goal_constraints(
            frame_P_current=root_P_tip,
            frame_P_goal=nearest,
            cruise_velocity=self.cruise_linear_velocity,
            quadratic_weight=self.weight,
        )

        artifacts.error = distance
        return artifacts
