"""
Tasks that point an axis of a link at a goal point.
"""

from __future__ import annotations

from dataclasses import dataclass

from giskardpy.motion_statechart.graph_node import MotionNodeArtifacts
from giskardpy.motion_statechart.mixins import (
    HasCruiseAngularVelocityParameter,
    HasGoalPointParameter,
    HasPointingAxisParameter,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianTask
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

# %% pointing an axis at a point


@dataclass(eq=False, repr=False, kw_only=True)
class Pointing(
    CartesianTask,
    HasGoalPointParameter,
    HasPointingAxisParameter,
    HasCruiseAngularVelocityParameter,
):
    """
    Will orient :attr:`pointing_axis` at :attr:`goal_point`, with an error in radians.
    """

    @property
    def goal_reference_frame(self) -> KinematicStructureEntity:
        return self.goal_point.reference_frame

    def build_artifacts(self) -> MotionNodeArtifacts:
        """
        Build motion constraints that swing the pointing axis onto :attr:`goal_point`.

        :return: The artifacts of this task, whose error is the angle between the
            pointing axis and the goal direction.
        """
        artifacts = MotionNodeArtifacts()

        tip_V_pointing_axis = self.context.world.transform(
            target_frame=self.kinematic_chain.tip, spatial_object=self.pointing_axis
        )
        tip_V_pointing_axis.scale(a=1)

        root_T_tip = self.context.world.compose_forward_kinematics_expression(
            root=self.kinematic_chain.root, tip=self.kinematic_chain.tip
        )

        root_P_goal_point = self.root_T_goal_reference_frame @ self.goal_point

        root_V_goal_axis = root_P_goal_point - root_T_tip.position
        root_V_goal_axis.scale(a=1)
        root_V_pointing_axis = root_T_tip @ tip_V_pointing_axis
        root_V_pointing_axis.visualisation_frame = self.kinematic_chain.tip
        root_V_goal_axis.visualisation_frame = self.kinematic_chain.tip

        tip_V_goal_axis = root_T_tip.inverse() @ root_V_goal_axis
        tip_V_goal_axis.scale(a=1)
        artifacts.geometry.add_vector_goal_constraints(
            frame_V_current=tip_V_goal_axis,
            frame_V_goal=tip_V_pointing_axis,
            cruise_velocity=self.cruise_angular_velocity,
            quadratic_weight=self.weight,
        )
        self.add_goal_and_current_debug_expressions(
            artifacts=artifacts, goal=root_V_goal_axis, current=root_V_pointing_axis
        )

        artifacts.error = root_V_pointing_axis.angle_between(other=root_V_goal_axis)
        return artifacts


@dataclass(eq=False, repr=False, kw_only=True)
class PointingCone(
    CartesianTask,
    HasGoalPointParameter,
    HasPointingAxisParameter,
    HasCruiseAngularVelocityParameter,
):
    """
    Will orient :attr:`pointing_axis` at :attr:`goal_point` with a cone-shaped tolerance
    region, with an error in radians.
    """

    cone_theta: float = 0.0
    """
    Slack cone region in radians.
    """

    @property
    def goal_reference_frame(self) -> KinematicStructureEntity:
        return self.goal_point.reference_frame

    def build_artifacts(self) -> MotionNodeArtifacts:
        """
        Build motion constraints that swing the pointing axis into the goal cone.

        :return: The artifacts of this task, whose error is the angle between the
            pointing axis and the nearest direction inside the cone.
        """
        artifacts = MotionNodeArtifacts()
        tip_V_pointing_axis = self.context.world.transform(
            target_frame=self.kinematic_chain.tip, spatial_object=self.pointing_axis
        )
        tip_V_pointing_axis.scale(a=1)

        root_T_tip = self.context.world.compose_forward_kinematics_expression(
            root=self.kinematic_chain.root, tip=self.kinematic_chain.tip
        )

        root_P_goal_point = self.root_T_goal_reference_frame @ self.goal_point

        root_V_goal_axis = root_P_goal_point - root_T_tip.position
        root_V_goal_axis.scale(a=1)
        root_V_pointing_axis = root_T_tip.dot(other=tip_V_pointing_axis)
        root_V_pointing_axis.visualisation_frame = self.kinematic_chain.tip

        root_V_goal_axis.visualisation_frame = self.kinematic_chain.tip

        root_V_goal_axis_proj = root_V_pointing_axis.project_to_cone(
            frame_V_cone_axis=root_V_goal_axis, cone_theta=self.cone_theta
        )
        root_V_goal_axis_proj.visualisation_frame = self.kinematic_chain.tip

        artifacts.geometry.add_vector_goal_constraints(
            frame_V_current=root_V_pointing_axis,
            frame_V_goal=root_V_goal_axis_proj,
            cruise_velocity=self.cruise_angular_velocity,
            quadratic_weight=self.weight,
        )
        self.add_goal_and_current_debug_expressions(
            artifacts=artifacts,
            goal=root_V_goal_axis_proj,
            current=root_V_pointing_axis,
        )

        artifacts.error = root_V_pointing_axis.angle_between(
            other=root_V_goal_axis_proj
        )
        return artifacts
