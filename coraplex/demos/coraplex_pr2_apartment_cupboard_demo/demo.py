"""
The PR2 drives up to the tall cabinet holding the oven and opens the cupboard above the
oven with its left arm and closes it again, on the real robot by default or in kinematic simulation with
:class:`~coraplex.plans.executors.KinematicallySimulatedPlanExecutor`. Needs the
``iai_apartment`` package built in the sourced ROS workspace.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import PlanExecutor, RealRobotPlanExecutor
from coraplex.robot_plans.actions.core.container import CloseAction, OpenAction
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveTorsoAction,
    ParkArmsAction,
)
from cramph.composites import Sequence
from cramph.context import ContextExtension, StatechartContext
from cramph.statechart import Statechart
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix, Pose2D
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import Handle
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World

# %% what the scene is built from


class SceneFile(StrEnum):
    """
    The files the demonstration builds its scene from, as ``package://`` URIs.
    """

    APARTMENT = "package://iai_apartment/urdf/apartment.urdf"
    """
    The apartment the PR2 works in.
    """


class ApartmentBody(StrEnum):
    """
    The apartment's own bodies the demonstration reads.
    """

    ROOT = "apartment_root"
    """
    The apartment's root, which marks whether the scene was already populated.
    """

    CUPBOARD_HANDLE = "handle_cab1_top_door"
    """
    The handle of the cupboard door above the oven, in the tall cabinet that holds it.
    """


# %% the demonstration


@dataclass(kw_only=True)
class PR2ApartmentCupboardDemonstration(RobotDemonstration):
    """
    The PR2 opens the cupboard above the oven in the apartment and closes it again.
    """

    ros_node_name: str = "pr2_apartment_cupboard_demo_node"
    """
    Name of the node a run registers.
    """

    robot_start: HomogeneousTransformationMatrix = field(
        default_factory=lambda: HomogeneousTransformationMatrix.from_xyz_rpy(
            1.1, 2.5, 0
        )
    )
    """
    Where a simulated PR2 stands before the plan begins, in the apartment's frame: facing
    away from the cabinets, so its outstretched arms touch nothing before they park.
    """

    cupboard_stand: Pose2D = field(
        default_factory=lambda: Pose2D.from_xy_yaw(x=1.3, y=1.85, yaw=math.pi)
    )
    """
    Where the PR2 stands to open the cupboard, in the apartment's frame: facing the
    cabinet, with its left shoulder in front of the handle and the door swinging open
    past its left side.
    """

    def scene_specification(self) -> WorldSpecification:
        """
        :return: The apartment.
        """
        return WorldSpecification.from_urdf(SceneFile.APARTMENT)

    def robot_specification(self) -> RobotSpecification:
        """
        :return: The PR2, placed at :attr:`robot_start` through its localization.
        """
        return RobotSpecification(
            semantic_annotation_type=self.used_robot,
            localization_pose=self.robot_start,
        )

    def is_scene_populated(self, *, world: World) -> bool:
        return world.is_kinematic_structure_entity_in_world_by_name(ApartmentBody.ROOT)

    def populate_scene(self, *, world: World) -> None:
        """
        Annotate the handle of the cupboard above the oven.
        """
        with world.modify_world():
            world.add_semantic_annotation_recursively(
                Handle(root=world.get_body_by_name(ApartmentBody.CUPBOARD_HANDLE))
            )

    def build_context_extensions(self, *, world: World) -> list[ContextExtension]:
        return [
            RobotAccess(
                robot=world.get_semantic_annotations_by_type(self.used_robot)[0]
            ),
        ]

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        """
        Drive in front of the tall cabinet with the torso raised, open the cupboard
        above the oven with the left arm, close it again, and park the arms.
        """
        world = context.world
        robot = context.require_extension(extension_type=RobotAccess).robot
        handle_body = world.get_body_by_name(ApartmentBody.CUPBOARD_HANDLE)
        [handle] = [
            handle
            for handle in world.get_semantic_annotations_by_type(Handle)
            if handle.root is handle_body
        ]
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ParkArmsAction(arms=robot.all_arms),
                    MoveTorsoAction(torso_state=TorsoState.HIGH),
                    NavigateAction(
                        planar_goal_pose=Pose2D(
                            position=self.cupboard_stand.position,
                            yaw=self.cupboard_stand.yaw,
                            reference_frame=world.root,
                        )
                    ),
                    OpenAction(
                        grasp_candidate=GraspCandidate.from_body_origin(
                            graspable=handle
                        ),
                        arm=robot.left_arm,
                    ),
                    CloseAction(
                        grasp_candidate=GraspCandidate.from_body_origin(
                            graspable=handle
                        ),
                        arm=robot.left_arm,
                    ),
                    ParkArmsAction(arms=robot.all_arms),
                ]
            )
        )
        return statechart


def main(
    executor_type: type[PlanExecutor] = RealRobotPlanExecutor,
) -> World:
    """
    Run the demonstration.

    :param executor_type: The executor running the plan, which decides whether it
        drives the real robot or simulates it.
    :return: The world the demonstration acted on.
    """
    return PR2ApartmentCupboardDemonstration(
        used_robot=PR2, executor_type=executor_type, collision_avoidance=True
    ).run()


if __name__ == "__main__":
    main()
