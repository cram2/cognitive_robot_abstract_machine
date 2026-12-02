"""
Plan cereal grasps with Simox and execute standard CoraPlex actions in simulation.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

from typing_extensions import TYPE_CHECKING

from coraplex.demonstrations import RobotDemonstration
from coraplex.external_interfaces.exceptions import SimoxPlanningFailed
from coraplex.external_interfaces.simox_grasp_planner import (
    SimoxConfiguration,
    SimoxGraspPlanner,
    RosSimoxService,
)
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.robot_plans.actions.composite.transporting import PickAndPlaceAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
from cramph.composites import Sequence
from cramph.statechart import Statechart
from krrood.entity_query_language.factories import a, variable_from
from krrood.patterns.path_enumeration import PathEnumeration
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.adapters.package_resolver import PackageUriResolver
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import Cereal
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

# %% simulation scene and actions


class SceneFile(PathEnumeration):
    """
    Files relative to an optional custom scene directory.
    """

    APARTMENT = "worlds/apartment.urdf"
    CEREAL = "objects/breakfast_cereal.stl"

    def locate(self, *, resource_directory: Path | None) -> str:
        """
        :return: The file in the custom directory or the ROS asset package.
        """
        if resource_directory is not None:
            return str(resource_directory / self)
        uri = (
            f"package://iai_apartment/urdf/{self.name}"
            if self is SceneFile.APARTMENT
            else f"package://iai_objects/objects/{self.name}"
        )
        return PackageUriResolver().resolve(uri)


@dataclass(kw_only=True)
class SimoxDemonstration(RobotDemonstration):
    """
    Try ranked Simox candidates through the shared manipulation pipeline.
    """

    used_robot: type[AbstractRobot] = PR2
    """
    Robot whose tool calibration is supplied to the planner.
    """

    ros_node_name: str = "simox_demo_client"
    """
    Node name registered for a run.
    """

    planner: SimoxGraspPlanner | None = None
    """
    External planner supplied by a caller, or None to borrow the demo's ROS node.
    """

    configuration: SimoxConfiguration | None = None
    """
    Model and search settings for the planner created from the demo's ROS node.
    """

    resource_directory: Path | None = None
    """
    Custom resource directory, or None to use the ROS asset packages.
    """

    cereal_body_name: str = "cereal"
    """
    Name assigned to the cereal body in the simulated scene.
    """

    cereal_start: HomogeneousTransformationMatrix3Dimensional = field(
        default_factory=lambda: (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=2.37, y=1.8, z=1.0487
            )
        )
    )
    """
    Cereal placement in the simulated apartment, in metres.
    """

    robot_start: HomogeneousTransformationMatrix3Dimensional = field(
        default_factory=lambda: (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1.72, y=1.8)
        )
    )
    """
    Initial simulated robot base placement.
    """

    placement_offset: float = 0.2
    """
    Cereal displacement along the world's y axis, in metres.
    """

    torso_state: TorsoState = TorsoState.MID
    """
    Torso posture for approaching the simulated counter.
    """

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification.from_urdf(
            SceneFile.APARTMENT.locate(resource_directory=self.resource_directory)
        )

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(
            semantic_annotation_type=self.used_robot, localization_pose=self.robot_start
        )

    def is_scene_populated(self, *, world: World) -> bool:
        return bool(world.get_semantic_annotations_by_type(Cereal))

    def populate_scene(self, *, world: World) -> None:
        """
        Add the cereal carton at its simulated start pose.
        """
        SemanticAnnotationWithRootSpecification(
            name=self.cereal_body_name,
            semantic_annotation_type=Cereal,
            root_specification=BodySpecification.mesh(
                name=self.cereal_body_name,
                filename=SceneFile.CEREAL.locate(
                    resource_directory=self.resource_directory
                ),
            ),
        ).spawn(world, parent_T_self=self.cereal_start)

    def build_context_extensions(self, *, world: World) -> list[ContextExtension]:
        [robot] = world.get_semantic_annotations_by_type(self.used_robot)
        return [RobotAccess(robot=robot), StatementGrounding()]

    @property
    def grasp_planner(self) -> SimoxGraspPlanner:
        """
        :return: The supplied planner or a ROS planner for this run.
        """
        if self.planner is not None:
            return self.planner
        if self.configuration is None or self.ros_node is None:
            raise SimoxPlanningFailed(
                reason="The demo needs a model configuration and a ROS session"
            )
        return SimoxGraspPlanner(
            configuration=self.configuration,
            service=RosSimoxService(node=self.ros_node),
        )

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        robot = context.require_extension(extension_type=RobotAccess).robot
        cereal = context.world.get_semantic_annotations_by_type(Cereal)[0]
        arm = robot.get_right_arm_if_specified()
        results = self.grasp_planner.plan_grasps_for_body(
            graspable=cereal, arm=arm, robot_frame=robot.root
        )
        cereal_pose = cereal.root.global_pose
        target = Pose3Dimensional(
            position=Point3Dimensional(
                x=float(cereal_pose.position.x),
                y=float(cereal_pose.position.y) + self.placement_offset,
                z=float(cereal_pose.position.z),
            ),
            orientation=cereal_pose.orientation,
            reference_frame=context.world.root,
        )
        pick_and_place = a(PickAndPlaceAction)(
            pick_up=a(PickUpAction)(
                grasp_candidate=variable_from([result.candidate for result in results]),
                arm=arm,
            ),
            place=PlaceAction(arm=arm, graspable=cereal, goal_pose=target),
        )
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ParkArmsAction(arms=robot.all_arms),
                    MoveTorsoAction(torso_state=self.torso_state),
                    pick_and_place,
                    ParkArmsAction(arms=robot.all_arms),
                ]
            )
        )
        return statechart

    def tear_down(self) -> None:
        """
        Stop publishing the simulated world before releasing the ROS session.
        """
        with ExitStack() as cleanup:
            if self.ros_session is not None and not self.ros_session.owns_context:
                cleanup.callback(self.ros_session.stop)
                self.ros_session = None
            cleanup.callback(super().tear_down)
            if self.visualization is not None:
                self.visualization.stop()


# %% command line


def main() -> None:
    """
    Run the simulated PR2 with an independently running local Simox service.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-xml", type=Path, required=True)
    parser.add_argument("--num-grasps", type=int, default=15)
    parser.add_argument("--timeout-ms", type=int, default=30000)
    arguments = parser.parse_args()
    configuration = SimoxConfiguration.from_pr2_model(
        robot_model_path=arguments.robot_xml.resolve()
    )
    configuration.num_grasps_to_plan = arguments.num_grasps
    configuration.timeout_ms = arguments.timeout_ms
    SimoxDemonstration(configuration=configuration).run()


if __name__ == "__main__":
    main()
