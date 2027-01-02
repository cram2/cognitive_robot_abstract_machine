"""
Plan carton grasps with Simox and execute standard CoraPlex actions in simulation.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import product
from logging import getLogger
from math import atan2, pi, radians
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from typing_extensions import TYPE_CHECKING

from coraplex.demonstrations import RobotDemonstration
from coraplex.external_interfaces.exceptions import (
    NoSimoxCandidates,
    SimoxPlanningFailed,
)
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
from coraplex.simox_demo_profiles import Carton, DemoRobot, TabletopScene
from coraplex.simox_grasp_approach import (
    CartonGraspOrder,
    CartonGraspScore,
    GraspApproach,
)
from coraplex.simox_grasp_visualization import GraspOverlay
from cramph.composites import Sequence, StatementNode
from cramph.data_types import LifeCycleValue
from cramph.statechart import Statechart
from krrood.entity_query_language.factories import a, variable_from
from krrood.patterns.path_enumeration import PathEnumeration
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.adapters.package_resolver import PackageUriResolver
from semantic_digital_twin.datastructures.definitions import (
    GripperState,
    StaticJointState,
    TorsoState,
)
from semantic_digital_twin.grasping.surface_grasp import SurfaceGrasp
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification

if TYPE_CHECKING:
    from coraplex.plans.executors import PlanExecutor
    from cramph.context import ContextExtension, StatechartContext
    from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
    from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
    from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
    from semantic_digital_twin.world_description.world_entity import Body
    from semantic_digital_twin.world import World

# %% simulation scene and actions


class SceneFile(PathEnumeration):
    """
    Files relative to an optional custom scene directory.
    """

    APARTMENT = "worlds/apartment.urdf"
    CEREAL = "objects/breakfast_cereal.stl"
    MILK = "objects/milk.stl"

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
        return PackageUriResolver().resolve(uri=uri)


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

    torso_state: TorsoState | None = TorsoState.MID
    """
    Torso posture for approaching the simulated counter.
    """

    robot_profile: DemoRobot = DemoRobot.PR2
    """
    Robot model paired with this simulation scene.
    """

    carton: Carton = Carton.CEREAL
    """
    Which carton the plan picks up and places.
    """

    surface_grasp_supplement: bool = False
    """
    Enable additional grasps on the upper part of the carton.
    """

    grasp_approach: GraspApproach = GraspApproach.AUTO
    """
    Direction to try before the remaining candidates.
    """

    simox_prefix_count: int = 3
    """
    Number of Simox candidates before the surface supplement in quality order.
    """

    approach_clearance: float | None = None
    """
    Override the standard approach distance for a calibrated tabletop scene.
    """

    placement_goal: Pose3Dimensional | None = field(init=False, default=None)
    """
    Target pose given to the place action.
    """

    show_grasps: bool = False
    """
    Publish ranked and selected grasps for this demonstration in RViz.
    """

    _grasp_overlay: GraspOverlay | None = field(init=False, default=None)
    """
    The grasp visualization attached to the live executor for this run.
    """

    _grasp_scores: dict[GraspCandidate, CartonGraspScore] = field(
        init=False, default_factory=dict
    )
    """
    Scores of the poses offered to the manipulation statement.
    """

    _pick_and_place: StatementNode | None = field(init=False, default=None)
    """
    The statement whose completed candidate identifies the executed grasp.
    """

    @property
    def carton_mesh(self) -> str:
        """
        Locate the selected carton's mesh in the scene assets.
        """
        scene_file = (
            SceneFile.CEREAL if self.carton is Carton.CEREAL else SceneFile.MILK
        )
        return scene_file.locate(resource_directory=self.resource_directory)

    def scene_specification(self) -> WorldSpecification:
        return WorldSpecification.from_urdf(
            file_path=SceneFile.APARTMENT.locate(
                resource_directory=self.resource_directory
            )
        )

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(
            semantic_annotation_type=self.used_robot, localization_pose=self.robot_start
        )

    def is_scene_populated(self, *, world: World) -> bool:
        return bool(
            world.get_semantic_annotations_by_type(
                semantic_annotation_type=self.carton.annotation
            )
        )

    def target_carton(self, *, world: World) -> IsGraspable:
        """
        Return the selected carton's annotation in this scene.
        """
        [carton] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=self.carton.annotation
        )
        return carton

    def populate_scene(self, *, world: World) -> None:
        """
        Add the selected carton at the simulated apartment counter.
        """
        name = (
            self.cereal_body_name if self.carton is Carton.CEREAL else self.carton.value
        )
        pose = (
            self.cereal_start
            if self.carton is Carton.CEREAL
            else HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=2.37, y=1.8, z=1.0345
            )
        )
        SemanticAnnotationWithRootSpecification(
            name=name,
            semantic_annotation_type=self.carton.annotation,
            root_specification=BodySpecification.mesh(
                name=name, filename=self.carton_mesh
            ),
        ).spawn(world=world, parent_T_self=pose)

    def build_simulated_world(self) -> World:
        """
        Use the apartment for PR2 or the selected robot's tabletop scene.
        """
        world = (
            super().build_simulated_world()
            if self.robot_profile is DemoRobot.PR2
            else self._build_tabletop_world()
        )
        if self.collision_avoidance:
            [robot] = world.get_semantic_annotations_by_type(
                semantic_annotation_type=self.used_robot
            )
            if self.robot_profile is DemoRobot.TIAGO:
                robot.get_torso().get_joint_state_by_type(
                    state_type=self.torso_state
                ).apply_to(world=world)
            for arm in robot.all_arms:
                arm.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
                    world=world
                )
        return world

    def _build_tabletop_world(self) -> World:
        """
        Use the scene that matches the external tabletop robot model.
        """
        if self.configuration is None:
            raise SimoxPlanningFailed(
                reason="A model configuration is required for the tabletop scene"
            )
        return TabletopScene(
            robot=self.robot_profile,
            robot_model_path=self.configuration.robot_model_path,
            carton=self.carton,
            mesh_path=self.carton_mesh,
        ).build()

    def build_context_extensions(self, *, world: World) -> list[ContextExtension]:
        [robot] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=self.used_robot
        )
        return [RobotAccess(robot=robot), StatementGrounding()]

    def create_executor(self, *, world: World) -> PlanExecutor:
        """
        Attach the optional grasp overlay to the live demonstration executor.
        """
        executor = super().create_executor(world=world)
        node = self.ros_node
        if self.show_grasps and node is not None:
            self._grasp_overlay = GraspOverlay(
                node=node, root_frame_name=str(world.root.name)
            )
            executor.extensions.insert(0, self._grasp_overlay)
        return executor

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

    def candidates(
        self, *, graspable: IsGraspable, arm: Arm, robot_root: Body
    ) -> list[GraspCandidate]:
        """
        Return the candidates in the order they will be tried for placement.
        """
        self._grasp_scores.clear()
        try:
            ranked = self.grasp_planner.plan_grasps_for_body(
                graspable=graspable, arm=arm, robot_frame=robot_root
            )
        except NoSimoxCandidates:
            if not self.surface_grasp_supplement:
                raise
            getLogger(__name__).info(
                "Simox returned no candidates. Trying the enabled surface grasps."
            )
            ranked = []
        grasps = [result.candidate for result in ranked]
        supplement = (
            self.surface_grasps(graspable=graspable, arm=arm, robot_root=robot_root)
            if self.surface_grasp_supplement
            else []
        )
        if self._grasp_overlay is not None:
            self._grasp_overlay.set_candidates(ranked=ranked, surface=supplement)
        count = self.simox_prefix_count
        offered = grasps[:count] + supplement + grasps[count:]
        if self.grasp_approach is GraspApproach.ANY or len(offered) < 2:
            return offered
        order = CartonGraspOrder.from_scene(
            graspable=graspable, robot_root=robot_root, approach=self.grasp_approach
        )
        self._grasp_scores = {
            candidate: order.score(candidate=candidate) for candidate in offered
        }
        return sorted(offered, key=self._grasp_scores.__getitem__)

    def report_grasp_selection(self) -> None:
        """
        Print whether the completed placement used the preferred direction or a
        fallback.
        """
        task = self._pick_and_place
        if task is None or task.life_cycle_state is not LifeCycleValue.SUCCEEDED:
            return
        completed = task.grounded_nodes[-1]
        if not isinstance(completed, PickAndPlaceAction):
            return
        score = self._grasp_scores.get(completed.pick_up.grasp_candidate)
        if score is None:
            return
        preferred = (
            GraspApproach.FRONT
            if self.grasp_approach is GraspApproach.AUTO
            else self.grasp_approach
        )
        if score.outside_preferred_direction:
            print(f"Placement used a fallback grasp for the {preferred} preference.")
            return
        print(f"Placement used the preferred {preferred} approach.")

    def surface_grasps(
        self, *, graspable: IsGraspable, arm: Arm, robot_root: Body
    ) -> list[GraspCandidate]:
        """
        Propose upper carton grasps that fit within the open gripper width.
        """
        world = graspable.root.space
        gripper = arm.end_effector
        with world.reset_state_context():
            gripper.get_joint_state_by_type(state_type=GripperState.OPEN).apply_to(
                world=world
            )
            opening = gripper.fingertips.separation
        mesh = graspable.grasp_surface()
        approach_axis = 1 - int(np.argmin(mesh.extents[:2]))
        robot_position = world.transform(
            spatial_object=robot_root.global_pose, target_frame=graspable.root
        ).position.to_np()
        outward = np.zeros(2)
        outward[approach_axis] = (
            1.0
            if robot_position[approach_axis] >= mesh.centroid[approach_axis]
            else -1.0
        )
        yaw = atan2(outward[1], outward[0])
        grasps = []
        for tilt, roll in product((25, 40, 55), (pi / 2, -pi / 2)):
            sample = SurfaceGrasp(
                yaw=yaw,
                height=0.92,
                depth=float(mesh.extents[approach_axis]) / 4,
                pitch=radians(tilt),
                roll=roll,
            )
            if not sample.reaches_surface_of(graspable=graspable):
                continue
            grasp = sample.grasp_candidate(graspable=graspable)
            if grasp.width_along_closing_axis <= opening:
                grasps.append(grasp)
        return grasps

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        """
        Show the scene, request live grasps, and ground the pick-and-place task.
        """
        robot = context.require_extension(extension_type=RobotAccess).robot
        carton = self.target_carton(world=context.world)
        arm = robot.get_right_arm_if_specified()
        if arm is None:
            [arm] = robot.all_arms
        if self.visualization is not None:
            self.visualization.start(world=context.world)
        grasps = self.candidates(graspable=carton, arm=arm, robot_root=robot.root)
        if not grasps:
            raise NoSimoxCandidates(
                reason="No grasp candidates fit this carton and gripper"
            )
        start = carton.root.global_pose
        self.placement_goal = Pose3Dimensional(
            position=Point3Dimensional(
                x=float(start.position.x),
                y=float(start.position.y) + self.placement_offset,
                z=float(start.position.z),
            ),
            orientation=start.orientation,
            reference_frame=context.world.root,
        )
        query = variable_from(grasps)
        pickup = (
            a(PickUpAction)(grasp_candidate=query, arm=arm)
            if self.approach_clearance is None
            else a(PickUpAction)(
                grasp_candidate=query,
                arm=arm,
                approach_clearance=self.approach_clearance,
            )
        )
        pick_and_place = StatementNode(
            statement=a(PickAndPlaceAction)(
                pick_up=pickup,
                place=PlaceAction(
                    arm=arm, graspable=carton, goal_pose=self.placement_goal
                ),
            )
        )
        self._pick_and_place = pick_and_place
        if self._grasp_overlay is not None:
            self._grasp_overlay.task = pick_and_place
        actions = [ParkArmsAction(arms=robot.all_arms)]
        if self.torso_state is not None:
            actions.append(MoveTorsoAction(torso_state=self.torso_state))
        actions.extend([pick_and_place, ParkArmsAction(arms=robot.all_arms)])
        statechart = Statechart(context=context)
        statechart.add_node(node=Sequence(nodes=actions))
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
                cleanup.callback(self.visualization.stop)
            if self._grasp_overlay is not None:
                cleanup.callback(self._grasp_overlay.close)
                self._grasp_overlay = None


# %% placement result


@dataclass(kw_only=True)
class PlacementResult:
    """
    Errors and release state for the simulated placement action.
    """

    translation_error_m: float
    """
    Distance from the final carton origin to the placement goal.
    """

    rotation_error_deg: float
    """
    Smallest angle between the final and target orientations.
    """

    released: bool
    """
    Whether the carton is attached to the scene and free of the gripper.
    """

    @classmethod
    def measure(
        cls, *, goal: Pose3Dimensional, carton: IsGraspable, world: World
    ) -> PlacementResult:
        """
        Measure translation and rotation in the world frame after execution.
        """
        expected = goal.to_np()
        final = carton.root.global_pose.to_np()
        rotation = Rotation.from_matrix(expected[:3, :3].T @ final[:3, :3])
        return cls(
            translation_error_m=float(np.linalg.norm(expected[:3, 3] - final[:3, 3])),
            rotation_error_deg=float(np.rad2deg(rotation.magnitude())),
            released=carton.root.parent_connection.parent is world.root,
        )

    def meets_goal(
        self, *, translation_limit_m: float = 0.01, rotation_limit_deg: float = 2.0
    ) -> bool:
        """
        Return whether the carton meets the local simulation placement limits.
        """
        return (
            self.released
            and self.translation_error_m <= translation_limit_m
            and self.rotation_error_deg <= rotation_limit_deg
        )


# %% command line


def profile_demo(
    *,
    robot: DemoRobot,
    carton: Carton,
    configuration: SimoxConfiguration,
    surface_fallback: bool | None = None,
    grasp_approach: GraspApproach = GraspApproach.AUTO,
) -> SimoxDemonstration:
    """
    Configure a collision-checked simulation matching the selected tabletop task.
    """
    if surface_fallback is None:
        surface_fallback = (
            robot is DemoRobot.PR2
            and carton is Carton.CEREAL
            and grasp_approach is not GraspApproach.ANY
        )
    demo = SimoxDemonstration(
        configuration=configuration,
        used_robot=robot.annotation,
        robot_profile=robot,
        carton=carton,
        surface_grasp_supplement=surface_fallback,
        grasp_approach=grasp_approach,
        collision_avoidance=True,
        event_segmentation=False,
    )
    if robot is DemoRobot.PR2:
        demo.placement_offset = 0.1
        if carton is Carton.CEREAL:
            demo.robot_start = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1.82, y=1.92
            )
            demo.torso_state = TorsoState.HIGH
            demo.approach_clearance = 0.08
    if robot is DemoRobot.TRACY:
        demo.torso_state = None
        demo.placement_offset = -0.15 if carton is Carton.CEREAL else 0.15
        demo.approach_clearance = 0.08
    if robot is DemoRobot.TIAGO:
        demo.placement_offset = -0.15
        demo.approach_clearance = 0.08
    if robot is DemoRobot.STRETCH:
        demo.torso_state = None
        demo.placement_offset = -0.09
        demo.approach_clearance = 0.07
    return demo


def main() -> None:
    """
    Run a simulated carton task using an independently started Simox service.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot-xml", type=Path, help="Override the model or select a non-PR2 bundle"
    )
    parser.add_argument("--num-grasps", type=int, default=15)
    parser.add_argument("--timeout-ms", type=int, default=45000)
    parser.add_argument(
        "--robot", type=DemoRobot, choices=list(DemoRobot), default=DemoRobot.PR2
    )
    parser.add_argument(
        "--object", type=Carton, choices=list(Carton), default=Carton.CEREAL
    )
    parser.add_argument(
        "--approach",
        type=GraspApproach,
        choices=list(GraspApproach),
        default=GraspApproach.AUTO,
        help="Prefer a grasp direction, with automatic fallback (default: auto)",
    )
    parser.add_argument(
        "--surface-fallback",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Include local surface candidates (default for directional PR2 cereal runs)",
    )
    parser.add_argument(
        "--show-grasps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show calculated and completed grasps in RViz",
    )
    arguments = parser.parse_args()
    if arguments.num_grasps <= 0 or arguments.timeout_ms <= 0:
        parser.error("--num-grasps and --timeout-ms must be positive")
    robot_model_path = arguments.robot_xml
    if robot_model_path is None:
        if arguments.robot is not DemoRobot.PR2:
            parser.error("--robot-xml is required for the selected robot")
        robot_model_path = (
            Path.home() / "grasp_planner/grasp_test_files/resources/robots/pr2/pr2.xml"
        )
    robot_model_path = robot_model_path.expanduser().resolve()
    if not robot_model_path.is_file():
        parser.error(f"Robot XML not found at {robot_model_path}. Supply --robot-xml.")
    configuration = arguments.robot.grasp_configuration(
        robot_model_path=robot_model_path
    )
    configuration.num_grasps_to_plan = arguments.num_grasps
    configuration.timeout_ms = arguments.timeout_ms
    demo = profile_demo(
        robot=arguments.robot,
        carton=arguments.object,
        configuration=configuration,
        surface_fallback=arguments.surface_fallback,
        grasp_approach=arguments.approach,
    )
    demo.show_grasps = arguments.show_grasps
    world = demo.run()
    demo.report_grasp_selection()
    result = PlacementResult.measure(
        goal=demo.placement_goal, carton=demo.target_carton(world=world), world=world
    )
    print(
        f"Placement error {result.translation_error_m * 1000:.3f} mm, "
        f"{result.rotation_error_deg:.3f} degrees. Released: {result.released}"
    )
    if not result.meets_goal():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
