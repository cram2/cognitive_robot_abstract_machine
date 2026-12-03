"""
Actions the Sage10k demonstrations need on top of those coraplex provides.
"""

from __future__ import annotations

from cramph.composites import StatementNode
from dataclasses import dataclass


import rustworkx

from krrood.entity_query_language.factories import a, an, variable
from coraplex.robot_plans.actions.base import SequentialAction
from cramph.node import StatechartNode
from coraplex.robot_plans.actions.core.container import OpenAction
from coraplex.robot_plans.actions.core.misc import MoveToReach
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.semantic_annotations import Door
from krrood_spatial_math.spatial_types import Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import (
    Point2Dimensional,
    Pose2Dimensional,
)
from semantic_digital_twin.world_description.graph_of_convex_sets.boxes import (
    PlanarGraphOfBoundingBoxes,
)


@dataclass(eq=False, repr=False, kw_only=True)
class Sage10kOpenDoor(SequentialAction):
    """
    Open a door.

    This action creates a Graph of Convex Sets (GCS) navigation map at the door handle.
    Using this GCS, an underspecified move to reach plan is sequenced with an opening
    action.
    """

    door: Door

    def create_steps(self) -> list[StatechartNode]:
        """
        Build the steps for reaching the handle and opening the door.

        A navigation map is created around the door handle and used to constrain an
        underspecified reach action, which is sequenced with an opening action.
        """
        gcs = PlanarGraphOfBoundingBoxes.navigation_map_at_target(
            target=self.door.handle.root
        )

        arm = self.robot.all_arms[0]

        min_p = self.door.handle.root.collision.min_point
        max_p = self.door.handle.root.collision.max_point

        x = min_p.x - 0.05
        y = (min_p.y + max_p.y) / 2
        z = (min_p.z + max_p.z) / 2

        pre_grasp_pose = Pose3Dimensional.from_xyz_rpy(
            x=x, y=y, z=z, reference_frame=self.door.handle.root
        )

        # Find a node in free space that is near the pre-grasp pose. gcs is planar, so
        # the query point is its floor-plane projection, not the full 3D position.
        target_node = gcs.node_of_point(
            point=Point2Dimensional.from_pose(pose=pre_grasp_pose)
        )

        gcs = gcs.create_subgraph(
            nodes=list(
                rustworkx.node_connected_component(
                    gcs.graph, gcs.box_to_index_map[target_node]
                )
            )
        )

        reach_query = a(MoveToReach)(
            target_pose_offset_robot=a(Pose2Dimensional)(
                position=a(Point2Dimensional)(x=..., y=..., reference_frame=None),
                yaw=...,
                reference_frame=None,
            ),
            hip_rotation=0.0,
            reference_T_grasp=pre_grasp_pose,
            arm=variable(Arm, self.world.semantic_annotations),
        )

        # constrain_to_free_space attaches the condition to the underlying Entity,
        # which is all a query evaluation needs. reach_query (the Match) tracks its
        # where conditions separately, for the parametrization that resolves this
        # plan's underspecified fields, so it also needs to know about the condition
        # -- appended directly rather than via Match.where(), since that would re-add
        # it to the Entity a second time.
        free_space_condition = gcs.constrain_to_free_space(
            variable=reach_query.target_pose_offset_robot.position
        )
        reach_query._where_conditions_.append(free_space_condition)
        reach_action = StatementNode(statement=reach_query)

        open_action = OpenAction.from_handle(handle=self.door.handle, arm=arm)

        return [reach_action, open_action]
