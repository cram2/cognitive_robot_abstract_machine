"""
PR2 manipulation through CoraPlex's standard executors.

For ROS 1 hardware, ROS 2 Giskard needs PR2 controller interfaces connected through
``ros1_bridge``. See the adjacent README for deployment and lab validation.
"""

from __future__ import annotations

# %% imports

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from enum import StrEnum
from typing_extensions import TYPE_CHECKING

from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import (
    KinematicallySimulatedPlanExecutor,
    RealRobotPlanExecutor,
    SimulatedPlanExecutor,
)
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
from krrood.patterns.path_enumeration import PathEnumeration
from cramph.composites import Sequence
from cramph.statechart import Statechart
from semantic_digital_twin.adapters.package_resolver import PackageUriResolver
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import Cereal, Milk
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Pose3Dimensional,
)

from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification

if TYPE_CHECKING:
    from cramph.context import ContextExtension, StatechartContext
    from semantic_digital_twin.robots.robot_parts import AbstractRobot
    from semantic_digital_twin.world import World

# %% choices


class DemonstrationTask(StrEnum):
    """
    The manipulation sequence to perform.
    """

    TORSO = "torso"
    ARMS = "arms"
    PICK_AND_PLACE = "pick-place"


class ExecutionMode(StrEnum):
    """
    Whether commands stay in the digital twin or reach the controller.
    """

    SIMULATION = "sim"
    HARDWARE = "real"


class DemonstrationResource(PathEnumeration):
    """
    Scene files relative to an optional custom resource directory.
    """

    APARTMENT = "worlds/apartment.urdf"
    CEREAL = "objects/breakfast_cereal.stl"
    MILK = "objects/milk.stl"

    def locate(self, *, resource_directory: Path | None) -> str:
        """
        :return: The scene file from the custom directory or the ROS asset package.
        """
        if resource_directory is not None:
            return str(resource_directory / self)
        uri = (
            f"package://iai_apartment/urdf/{self.name}"
            if self is DemonstrationResource.APARTMENT
            else f"package://iai_objects/objects/{self.name}"
        )
        return PackageUriResolver().resolve(uri)


# %% demonstration


@dataclass(kw_only=True)
class PR2Demonstration(RobotDemonstration):
    """
    Perform a PR2 manipulation sequence against a local or synchronized world.
    """

    used_robot: type[AbstractRobot] = PR2
    """
    Robot whose semantic annotations supply the arms and torso configurations.
    """

    ros_node_name: str = "pr2_coraplex_demo"
    """
    Node name passed to the ROS session in both execution modes.
    """

    task: DemonstrationTask = DemonstrationTask.TORSO
    """
    Sequence selected for this run.
    """

    cereal_body_name: str = DemonstrationResource.CEREAL.name
    """
    Existing cereal body to manipulate in the selected world.
    """

    placement_offset: float = 0.20
    """
    Displacement of the cereal along the world's y axis, in metres.
    """

    simulated_base_distance: float = 0.65
    """
    Initial separation of the simulated base from the cereal along x, in metres.
    """

    pick_and_place_torso_state: TorsoState = TorsoState.MID
    """
    Torso configuration for approaching and placing the cereal.
    """

    resource_directory: Path | None = None
    """
    Custom resource directory for the apartment and object meshes, or None to use the
    ROS asset packages.
    """

    cereal_start: HomogeneousTransformationMatrix3Dimensional = field(
        default_factory=lambda: (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=2.37, y=1.8, z=1.0487
            )
        )
    )
    """
    Initial cereal pose relative to the apartment root, in metres.
    """

    milk_start: HomogeneousTransformationMatrix3Dimensional = field(
        default_factory=lambda: (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=2.37, y=2, z=1.0345
            )
        )
    )
    """
    Initial milk pose relative to the apartment root, in metres.
    """

    def scene_specification(self) -> WorldSpecification:
        if self.task is not DemonstrationTask.PICK_AND_PLACE:
            return WorldSpecification()
        return WorldSpecification.from_urdf(
            DemonstrationResource.APARTMENT.locate(
                resource_directory=self.resource_directory
            ),
            objects=[
                SemanticAnnotationWithRootSpecification(
                    name=self.cereal_body_name,
                    semantic_annotation_type=Cereal,
                    root_specification=BodySpecification.mesh(
                        self.cereal_body_name,
                        DemonstrationResource.CEREAL.locate(
                            resource_directory=self.resource_directory
                        ),
                        parent_T_self=self.cereal_start,
                    ),
                ),
                SemanticAnnotationWithRootSpecification(
                    name=DemonstrationResource.MILK.name,
                    semantic_annotation_type=Milk,
                    root_specification=BodySpecification.mesh(
                        DemonstrationResource.MILK.name,
                        DemonstrationResource.MILK.locate(
                            resource_directory=self.resource_directory
                        ),
                        parent_T_self=self.milk_start,
                    ),
                ),
            ],
        )

    def robot_specification(self) -> RobotSpecification:
        if self.task is not DemonstrationTask.PICK_AND_PLACE:
            return RobotSpecification(semantic_annotation_type=self.used_robot)
        return RobotSpecification(
            semantic_annotation_type=self.used_robot,
            localization_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=float(self.cereal_start.position.x) - self.simulated_base_distance,
                y=float(self.cereal_start.position.y),
            ),
        )

    def is_scene_populated(self, *, world: World) -> bool:
        """
        Require a measured cereal body before starting a real pick-and-place run.

        See :meth:`RobotDemonstration.is_scene_populated`.
        """
        if self.task is not DemonstrationTask.PICK_AND_PLACE:
            return True
        if not issubclass(self.executor_type, SimulatedPlanExecutor):
            world.get_body_by_name(self.cereal_body_name)
            return True
        return any(body.name.name == self.cereal_body_name for body in world.bodies)

    def populate_scene(self, *, world: World) -> None:
        """
        Annotate the existing cereal body without changing its pose or geometry.
        """
        if self.task is not DemonstrationTask.PICK_AND_PLACE:
            return
        cereal_body = world.get_body_by_name(self.cereal_body_name)
        if any(
            annotation.root is cereal_body
            for annotation in world.get_semantic_annotations_by_type(Cereal)
        ):
            return
        with world.modify_world():
            world.add_semantic_annotation(Cereal(root=cereal_body))

    def build_context_extensions(self, *, world: World) -> list[ContextExtension]:
        self.populate_scene(world=world)
        robots = world.get_semantic_annotations_by_type(self.used_robot)
        robot = robots[0] if robots else self.used_robot.from_world(world)
        return [RobotAccess(robot=robot), StatementGrounding()]

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        robot = context.require_extension(extension_type=RobotAccess).robot
        statechart = Statechart(context=context)
        if self.task is DemonstrationTask.TORSO:
            statechart.add_node(
                node=Sequence(
                    nodes=[
                        MoveTorsoAction(torso_state=TorsoState.HIGH),
                        MoveTorsoAction(torso_state=TorsoState.LOW),
                    ]
                )
            )
            return statechart
        if self.task is DemonstrationTask.ARMS:
            statechart.add_node(
                node=Sequence(nodes=[ParkArmsAction(arms=list(robot.all_arms))])
            )
            return statechart

        arm = robot.get_right_arm_if_specified()
        cereal_body = context.world.get_body_by_name(self.cereal_body_name)
        cereal = next(
            annotation
            for annotation in context.world.get_semantic_annotations_by_type(Cereal)
            if annotation.root is cereal_body
        )
        cereal_pose = cereal_body.global_pose
        place_pose = Pose3Dimensional(
            position=Point3Dimensional(
                x=float(cereal_pose.position.x),
                y=float(cereal_pose.position.y) + self.placement_offset,
                z=float(cereal_pose.position.z),
            ),
            orientation=cereal_pose.orientation,
            reference_frame=context.world.root,
        )
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ParkArmsAction(arms=list(robot.all_arms)),
                    MoveTorsoAction(torso_state=self.pick_and_place_torso_state),
                    PickUpAction(
                        grasp_candidate=cereal.grasp_candidates()[0],
                        arm=arm,
                    ),
                    PlaceAction(
                        arm=arm,
                        graspable=cereal,
                        goal_pose=place_pose,
                    ),
                    ParkArmsAction(arms=list(robot.all_arms)),
                ],
            )
        )
        return statechart


# %% command line


def main() -> None:
    """
    Run the selected CoraPlex plan using the shared demonstration lifecycle.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        type=DemonstrationTask,
        choices=list(DemonstrationTask),
        default=DemonstrationTask.TORSO,
    )
    parser.add_argument(
        "--mode",
        type=ExecutionMode,
        choices=list(ExecutionMode),
        default=ExecutionMode.SIMULATION,
    )
    parser.add_argument(
        "--collision-avoidance",
        action="store_true",
        help="Enable collision avoidance for motion planning",
    )
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    logging.getLogger(__name__).info(
        "Starting PR2 %s demonstration (%s)", arguments.task, arguments.mode
    )
    demonstration = PR2Demonstration(
        task=arguments.task,
        executor_type=(
            RealRobotPlanExecutor
            if arguments.mode is ExecutionMode.HARDWARE
            else KinematicallySimulatedPlanExecutor
        ),
        collision_avoidance=arguments.collision_avoidance,
    )
    demonstration.run()


if __name__ == "__main__":
    main()
