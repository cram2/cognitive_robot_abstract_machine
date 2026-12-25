"""
The robot and the scenarios whose control loop the benchmark measures.
"""

from __future__ import annotations

import cProfile
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from typing_extensions import ClassVar

from cramph.composites import Parallel, Sequence
from cramph.executor import Pacer, RealTimePacer
from cramph.monitors import CheckTickCount
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from experiments.control_loop_experiments.control_loop_profiler import (
    CallTreeProfile,
    ControlLoopProfiler,
)
from giskardpy.middleware.ros2.giskard import Giskard
from giskardpy.middleware.ros2.giskard_tester import GiskardTester
from giskardpy.middleware.ros2.debug_output import DebugOutput
from giskardpy.middleware.ros2.robot_interface_config import (
    StandAloneRobotInterfaceConfig,
)
from giskardpy.middleware.ros2.server_config import GiskardServerConfig
from giskardpy.motion_statechart.context import MotionControlContext
from giskardpy.motion_statechart.tasks.collision_avoidance import (
    ExternalCollisionAvoidance,
    SelfCollisionAvoidance,
    UpdateTemporaryCollisionRules,
)
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.monitors.monitors import LocalMinimumReached
from giskardpy.motion_statechart.monitors.overwrite_state_monitors import (
    SetOdometry,
    SetSeedConfiguration,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from giskardpy.motion_statechart.tasks.joint_tasks import JointPositionList, JointState
from giskardpy.motion_statechart.tasks.pointing import Pointing
from giskardpy.qp.qp_controller_config import QPControllerConfig
from krrood.class_diagrams.class_diagram import ClassDiagram
from krrood.ontomatic.property_descriptor.attribute_introspector import (
    DescriptorAwareIntrospector,
)
from krrood.patterns.classproperty import classproperty
from krrood.symbol_graph.symbol_graph import Symbol, SymbolGraph
from krrood.symbolic_math.symbolic_math import logic_and
from krrood.utils import recursive_subclasses
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.adapters.ros import background_node
from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidExternalCollisions,
)
from semantic_digital_twin.robots.pr2 import PR2, PR2Joint
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain


# %% how much the measurement records


class PlotterMode(StrEnum):
    """
    Whether Giskard records the trajectory of the motion while it is measured.

    Recording costs time in every cycle, so the same motion is measured under both modes
    to show what it costs.
    """

    PLAIN = "plain"
    """
    Nothing is recorded, so only the control loop itself is measured.
    """

    DEBUG = "debug"
    """
    The trajectory is recorded and plotted, as it is when a motion is debugged.
    """

    @property
    def debug_output(self) -> DebugOutput:
        """
        :return: What the measured run asks Giskard to produce to debug it.
        """
        return DebugOutput(plots_trajectory=self is PlotterMode.DEBUG)


# %% the robot under measurement


@dataclass(kw_only=True)
class RealTimeStandAloneRobotInterfaceConfig(StandAloneRobotInterfaceConfig):
    """
    Simulates the motion in place, at the pace a robot is commanded at.
    """

    def create_pacer(self) -> Pacer:
        """
        Unlike :meth:`StandAloneRobotInterfaceConfig.create_pacer`, holds a simulated
        motion to real time as well.
        """
        return RealTimePacer()


@dataclass(kw_only=True)
class BenchmarkRobot(GiskardTester):
    """
    A PR2 that runs its motions in place at the pace of a real robot, so the control
    loop is measured without a simulator or hardware in between.
    """

    target_frequency: float = field(kw_only=True)
    """
    Frequency the controller is discretized for, in hertz.
    """

    default_joint_state: ClassVar[dict[str, float]] = {
        PR2Joint.RIGHT_ELBOW_FLEX: -0.15,
        PR2Joint.RIGHT_FOREARM_ROLL: 0,
        PR2Joint.RIGHT_SHOULDER_LIFT: 0,
        PR2Joint.RIGHT_SHOULDER_PAN: 0,
        PR2Joint.RIGHT_UPPER_ARM_ROLL: 0,
        PR2Joint.RIGHT_WRIST_FLEX: -0.10001,
        PR2Joint.RIGHT_WRIST_ROLL: 0,
        PR2Joint.LEFT_ELBOW_FLEX: -0.15,
        PR2Joint.LEFT_FOREARM_ROLL: 0,
        PR2Joint.LEFT_SHOULDER_LIFT: 0,
        PR2Joint.LEFT_SHOULDER_PAN: 0,
        PR2Joint.LEFT_UPPER_ARM_ROLL: 0,
        PR2Joint.LEFT_WRIST_FLEX: -0.10001,
        PR2Joint.LEFT_WRIST_ROLL: 0,
        PR2Joint.TORSO_LIFT: 0.2,
        PR2Joint.HEAD_PAN: 0,
        PR2Joint.HEAD_TILT: 0,
        PR2Joint.LEFT_GRIPPER_LEFT_FINGER: 0.55,
        PR2Joint.RIGHT_GRIPPER_LEFT_FINGER: 0.55,
    }
    """
    The neutral configuration the arms start from.
    """

    better_pose: ClassVar[dict[str, float]] = {
        PR2Joint.RIGHT_SHOULDER_PAN: -1.7125,
        PR2Joint.RIGHT_SHOULDER_LIFT: -0.25672,
        PR2Joint.RIGHT_UPPER_ARM_ROLL: -1.46335,
        PR2Joint.RIGHT_ELBOW_FLEX: -2.12,
        PR2Joint.RIGHT_FOREARM_ROLL: 1.76632,
        PR2Joint.RIGHT_WRIST_FLEX: -0.10001,
        PR2Joint.RIGHT_WRIST_ROLL: 0.05106,
        PR2Joint.LEFT_SHOULDER_PAN: 1.9652,
        PR2Joint.LEFT_SHOULDER_LIFT: -0.26499,
        PR2Joint.LEFT_UPPER_ARM_ROLL: 1.3837,
        PR2Joint.LEFT_ELBOW_FLEX: -2.12,
        PR2Joint.LEFT_FOREARM_ROLL: 16.99,
        PR2Joint.LEFT_WRIST_FLEX: -0.10001,
        PR2Joint.LEFT_WRIST_ROLL: 0,
        PR2Joint.TORSO_LIFT: 0.2,
        PR2Joint.LEFT_GRIPPER_LEFT_FINGER: 0.55,
        PR2Joint.RIGHT_GRIPPER_LEFT_FINGER: 0.55,
        PR2Joint.HEAD_PAN: 0,
        PR2Joint.HEAD_TILT: 0,
    }
    """
    The configuration with the arms tucked in, used when the robot has to drive around.
    """

    pocky_pose: ClassVar[dict[str, float]] = {
        PR2Joint.RIGHT_ELBOW_FLEX: -1.29610152504,
        PR2Joint.RIGHT_FOREARM_ROLL: -0.0301682323805,
        PR2Joint.RIGHT_SHOULDER_LIFT: 1.20324921318,
        PR2Joint.RIGHT_SHOULDER_PAN: -0.73456435706,
        PR2Joint.RIGHT_UPPER_ARM_ROLL: -0.70790051778,
        PR2Joint.RIGHT_WRIST_FLEX: -0.10001,
        PR2Joint.RIGHT_WRIST_ROLL: 0.258268529825,
        PR2Joint.LEFT_ELBOW_FLEX: -1.29610152504,
        PR2Joint.LEFT_FOREARM_ROLL: 0.0301682323805,
        PR2Joint.LEFT_SHOULDER_LIFT: 1.20324921318,
        PR2Joint.LEFT_SHOULDER_PAN: 0.73456435706,
        PR2Joint.LEFT_UPPER_ARM_ROLL: 0.70790051778,
        PR2Joint.LEFT_WRIST_FLEX: -0.1001,
        PR2Joint.LEFT_WRIST_ROLL: -0.258268529825,
        PR2Joint.TORSO_LIFT: 0.2,
        PR2Joint.HEAD_PAN: 0,
        PR2Joint.HEAD_TILT: 0,
        PR2Joint.LEFT_GRIPPER_LEFT_FINGER: 0.55,
        PR2Joint.RIGHT_GRIPPER_LEFT_FINGER: 0.55,
    }
    """
    The configuration with both arms stretched out in front of the robot.
    """

    def setup_giskard(self) -> Giskard:
        return Giskard(
            world_source=WorldSpecification(
                robots=[
                    RobotSpecification.specify_real_robot(semantic_annotation_type=PR2)
                ]
            ),
            robot_interface_config=RealTimeStandAloneRobotInterfaceConfig(),
            server_config=GiskardServerConfig(),
            qp_controller_config=QPControllerConfig(
                target_frequency=self.target_frequency
            ),
        )

    @property
    def control_delta_time(self) -> float:
        """
        Seconds one control cycle may take before the robot is commanded too late.

        :return: The length of one control cycle in seconds.
        """
        return self.giskard.executor.context.require_extension(
            extension_type=MotionControlContext
        ).qp_controller_config.control_time_step.total_seconds()

    def get_kinematic_structure_entity(self, *, name: str) -> KinematicStructureEntity:
        """
        The kinematic structure entity of the given name.

        :param name: Name of the kinematic structure entity in the world.
        :return: The entity registered under that name.
        """
        return self.client_world.get_kinematic_structure_entity_by_name(name=name)

    def teleport_to_configuration(self, *, joint_state: dict[str, float]) -> None:
        """
        Teleport the robot into the given configuration and reset its odometry.

        This runs as a motion of its own, so the measured motion starts from a defined
        state.

        :param joint_state: Target position for each connection, by connection name.
        """
        connections = {
            self.client_world.get_connection_by_name(name=name): target
            for name, target in joint_state.items()
        }
        motion_statechart = Statechart(context=self.api.context)
        seed_configuration = SetSeedConfiguration(
            name="initial configuration",
            seed_configuration=JointState.from_mapping(mapping=connections),
        )
        motion_statechart.add_node(node=seed_configuration)
        reached = seed_configuration.observes_true
        if self.has_odometry_joint():
            odometry = SetOdometry(
                name="initial pose",
                base_pose=HomogeneousTransformationMatrix3Dimensional(
                    reference_frame=self.client_world.root
                ),
            )
            motion_statechart.add_node(node=odometry)
            reached = logic_and(reached, odometry.observes_true)
        end = EndMotion(name="end")
        end.start_condition = reached
        motion_statechart.add_node(node=end)
        self.api.compile(statechart=motion_statechart)
        self.api.execute()

    def add_environment(
        self, *, name: str, package_path: str, pose: Pose3Dimensional
    ) -> None:
        """
        Load a whole environment into the world, which grows the cost of forward
        kinematics and collision checking.

        :param name: Name the environment is added under.
        :param package_path: Package path of the xacro or urdf describing the
            environment.
        :param pose: Where the environment is placed in the world.
        """
        self.add_urdf_to_world(name=name, file_path=package_path, pose=pose)


# %% scenarios


class BenchmarkScenarioName(StrEnum):
    """
    The names the scenarios are reported under.
    """

    CARTESIAN_GOAL_ONE_END_EFFECTOR = "cart_goal_1eef"
    AVOID_COLLISION_GO_AROUND_CORNER = "avoid_collision_go_around_corner"
    DRIVE_INTO_APARTMENT = "drive_into_apartment"
    POINTING_KITCHEN = "pointing_kitchen"
    LONG_SEQUENCE = "long_sequence"
    DEEPLY_NESTED_CASCADE = "deeply_nested_cascade"


@dataclass(kw_only=True)
class BenchmarkScenario(ABC):
    """
    One motion whose control loop is measured.
    """

    @classproperty
    @abstractmethod
    def name(cls) -> BenchmarkScenarioName:
        """
        :return: The name the scenario is reported under.
        """

    @abstractmethod
    def seed_joint_state(self, *, robot: BenchmarkRobot) -> dict[str, float]:
        """
        The configuration the robot is teleported into before the motion starts.

        :param robot: The robot the motion is measured on.
        :return: Target position for each connection, by connection name.
        """

    def prepare(self, *, robot: BenchmarkRobot) -> None:
        """
        Put everything the motion needs into the world before it is measured.

        :param robot: The robot the motion is measured on.
        """

    @abstractmethod
    def build_motion_statechart(self, *, robot: BenchmarkRobot) -> Statechart:
        """
        Describe the motion that is measured.

        :param robot: The robot the motion is measured on.
        :return: The statechart describing the measured motion.
        """


@dataclass(kw_only=True)
class CartesianGoalScenario(BenchmarkScenario):
    """
    Moves one gripper backwards, with nothing else active.

    The cheapest motion Giskard can run: no collision checking and a world holding
    nothing but the robot.
    """

    @classproperty
    def name(cls) -> BenchmarkScenarioName:
        return BenchmarkScenarioName.CARTESIAN_GOAL_ONE_END_EFFECTOR

    def seed_joint_state(self, *, robot: BenchmarkRobot) -> dict[str, float]:
        return robot.default_joint_state

    def build_motion_statechart(self, *, robot: BenchmarkRobot) -> Statechart:
        tip = robot.get_kinematic_structure_entity(name="r_gripper_tool_frame")
        motion_statechart = Statechart(context=robot.api.context)
        motion_statechart.add_node(
            node=(
                cartesian_goal := CartesianPose(
                    kinematic_chain=KinematicChain(
                        root=robot.get_kinematic_structure_entity(
                            name="base_footprint"
                        ),
                        tip=tip,
                    ),
                    goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
                        pos_x=-0.2, reference_frame=tip
                    ),
                )
            )
        )
        motion_statechart.add_node(node=EndMotion.when_true(node=cartesian_goal))
        return motion_statechart


@dataclass(kw_only=True)
class CollisionAvoidanceScenario(BenchmarkScenario):
    """
    Reaches around a table sized box, so collisions are checked in every cycle.
    """

    @classproperty
    def name(cls) -> BenchmarkScenarioName:
        return BenchmarkScenarioName.AVOID_COLLISION_GO_AROUND_CORNER

    def seed_joint_state(self, *, robot: BenchmarkRobot) -> dict[str, float]:
        return robot.pocky_pose

    def prepare(self, *, robot: BenchmarkRobot) -> None:
        """
        Put a 1 m box in front of the robot, see :meth:`BenchmarkScenario.prepare`.
        """
        robot.add_box_to_world(
            name="box",
            size=(1.0, 1.0, 1.0),
            pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1.2,
                z=0.3,
                reference_frame=robot.get_kinematic_structure_entity(name="map"),
            ),
        )

    def build_motion_statechart(self, *, robot: BenchmarkRobot) -> Statechart:
        motion_statechart = Statechart(context=robot.api.context)
        motion_statechart.add_node(
            node=CartesianPose(
                kinematic_chain=KinematicChain(
                    root=robot.default_root,
                    tip=robot.get_kinematic_structure_entity(
                        name="r_gripper_tool_frame"
                    ),
                ),
                goal_pose=Pose3Dimensional.from_xyz_axis_angle(
                    x=0.8,
                    y=-0.38,
                    z=0.84,
                    axis=Vector3Dimensional.Y(),
                    angle=np.pi / 2.0,
                    reference_frame=robot.default_root,
                ),
            )
        )
        motion_statechart.add_node(
            node=UpdateTemporaryCollisionRules(
                temporary_rules=[
                    AvoidExternalCollisions(
                        buffer_zone_distance=0.1,
                        violated_distance=0.0,
                        robot=robot.client_robot,
                    )
                ]
            )
        )
        motion_statechart.add_node(
            node=ExternalCollisionAvoidance(robot=robot.client_robot)
        )
        motion_statechart.add_node(node=(local_minimum := LocalMinimumReached()))
        motion_statechart.add_node(node=EndMotion.when_true(node=local_minimum))
        return motion_statechart


@dataclass(kw_only=True)
class ApartmentDrivingScenario(BenchmarkScenario):
    """
    Drives the base two meters through a fully loaded apartment.
    """

    @classproperty
    def name(cls) -> BenchmarkScenarioName:
        return BenchmarkScenarioName.DRIVE_INTO_APARTMENT

    def seed_joint_state(self, *, robot: BenchmarkRobot) -> dict[str, float]:
        return robot.better_pose

    def prepare(self, *, robot: BenchmarkRobot) -> None:
        """
        Load the IAI apartment, see :meth:`BenchmarkScenario.prepare`.
        """
        robot.add_environment(
            name="iai_apartment",
            package_path="package://iai_apartment/urdf/apartment.urdf",
            pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1.5, y=1.4, yaw=np.pi, reference_frame=robot.client_world.root
            ),
        )

    def build_motion_statechart(self, *, robot: BenchmarkRobot) -> Statechart:
        base = robot.get_kinematic_structure_entity(name="base_footprint")
        motion_statechart = Statechart(context=robot.api.context)
        motion_statechart.add_node(
            node=(
                cartesian_goal := CartesianPose(
                    kinematic_chain=KinematicChain(
                        root=robot.get_kinematic_structure_entity(name="map"), tip=base
                    ),
                    goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=0.4, y=-2.0, reference_frame=base
                    ),
                )
            )
        )
        motion_statechart.add_node(node=EndMotion.when_true(node=cartesian_goal))
        return motion_statechart


@dataclass(kw_only=True)
class KitchenPointingScenario(BenchmarkScenario):
    """
    Drives through a kitchen while keeping the camera on a fridge handle and folding the
    arms, so several tasks run at once in a large world.
    """

    @classproperty
    def name(cls) -> BenchmarkScenarioName:
        return BenchmarkScenarioName.POINTING_KITCHEN

    def seed_joint_state(self, *, robot: BenchmarkRobot) -> dict[str, float]:
        return robot.better_pose

    def prepare(self, *, robot: BenchmarkRobot) -> None:
        """
        Load the IAI kitchen, see :meth:`BenchmarkScenario.prepare`.
        """
        robot.add_environment(
            name="iai_kitchen",
            package_path="package://iai_kitchen/urdf_obj/iai_kitchen_python.urdf.xacro",
            pose=HomogeneousTransformationMatrix3Dimensional(
                reference_frame=robot.client_world.root
            ),
        )

    def build_motion_statechart(self, *, robot: BenchmarkRobot) -> Statechart:
        camera = robot.get_kinematic_structure_entity(name="head_mount_kinect_rgb_link")
        map_frame = robot.get_kinematic_structure_entity(name="map")
        pointing_axis = Vector3Dimensional.X(reference_frame=camera)
        handle_point = robot.client_world.compute_forward_kinematics(
            root=map_frame,
            tip=robot.get_kinematic_structure_entity(name="iai_fridge_door_handle"),
        ).position
        arm_pose = {
            name: position
            for name, position in robot.better_pose.items()
            if name not in (PR2Joint.HEAD_PAN, PR2Joint.HEAD_TILT)
        }
        motion_statechart = Statechart(context=robot.api.context)
        motion_statechart.add_node(
            node=(
                sequence := Sequence(
                    nodes=[
                        Pointing(
                            kinematic_chain=KinematicChain(root=map_frame, tip=camera),
                            goal_point=handle_point,
                            pointing_axis=pointing_axis,
                        ),
                        Parallel(
                            nodes=[
                                Pointing(
                                    kinematic_chain=KinematicChain(
                                        root=map_frame, tip=camera
                                    ),
                                    goal_point=handle_point,
                                    pointing_axis=pointing_axis,
                                ),
                                CartesianPose(
                                    kinematic_chain=KinematicChain(
                                        root=map_frame,
                                        tip=robot.get_kinematic_structure_entity(
                                            name="base_footprint"
                                        ),
                                    ),
                                    goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_axis_angle(
                                        y=2.0,
                                        axis=Vector3Dimensional.Z(),
                                        angle=1,
                                        reference_frame=robot.get_kinematic_structure_entity(
                                            name="base_footprint"
                                        ),
                                    ),
                                ),
                                JointPositionList(
                                    goal_state=JointState.from_str_dict(
                                        mapping=arm_pose, world=robot.client_world
                                    )
                                ),
                            ]
                        ),
                    ]
                )
            )
        )
        motion_statechart.add_node(node=EndMotion.when_true(node=sequence))
        return motion_statechart


@dataclass(kw_only=True)
class LongSequenceScenario(BenchmarkScenario):
    """
    Reaches a chain of waypoints with both grippers while avoiding self collisions.

    The motion is long on purpose: a short goal cannot say whether the cycle time is
    stable, and this one runs long enough for the tail of the distribution to mean
    something.
    """

    @classproperty
    def name(cls) -> BenchmarkScenarioName:
        return BenchmarkScenarioName.LONG_SEQUENCE

    def seed_joint_state(self, *, robot: BenchmarkRobot) -> dict[str, float]:
        return robot.better_pose

    waypoint_offsets: ClassVar[list[float]] = [-0.15, 0.15, -0.2, 0.2, -0.1, 0.1]
    """
    How far along x each waypoint moves the gripper, relative to the one before.
    """

    def build_motion_statechart(self, *, robot: BenchmarkRobot) -> Statechart:
        tips = [
            robot.get_kinematic_structure_entity(name="l_gripper_tool_frame"),
            robot.get_kinematic_structure_entity(name="r_gripper_tool_frame"),
        ]
        waypoints = [
            CartesianPose(
                kinematic_chain=KinematicChain(
                    root=robot.get_kinematic_structure_entity(name="base_footprint"),
                    tip=tips[index % len(tips)],
                ),
                goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
                    pos_x=offset, reference_frame=tips[index % len(tips)]
                ),
            )
            for index, offset in enumerate(self.waypoint_offsets)
        ]
        motion_statechart = Statechart(context=robot.api.context)
        motion_statechart.add_node(node=(sequence := Sequence(nodes=waypoints)))
        motion_statechart.add_node(
            node=SelfCollisionAvoidance(robot=robot.client_robot)
        )
        motion_statechart.add_node(node=EndMotion.when_true(node=sequence))
        return motion_statechart


@dataclass(kw_only=True)
class DeeplyNestedCascadeScenario(BenchmarkScenario):
    """
    Reaches a chain of waypoints, each buried under many nested sequences behind steps
    whose goal holds from the start.

    Whenever a step ends, its outcome climbs through every nesting level and the next
    step starts at the bottom of its own nesting within the same tick, so the statechart
    settles such a tick in a number of passes that grows with :attr:`nesting_depth`.
    """

    @classproperty
    def name(cls) -> BenchmarkScenarioName:
        return BenchmarkScenarioName.DEEPLY_NESTED_CASCADE

    nesting_depth: int = 7
    """
    How many sequences wrap each step, and again each stage of steps, so a step sits
    about twice as deep.
    """
    instant_steps_per_waypoint: int = 2
    """
    How many steps whose goal holds from the start run before each waypoint, each at the
    bottom of its own nesting.
    """
    waypoint_offsets: list[float] = field(
        default_factory=lambda: [-0.1, 0.1, -0.1, 0.1]
    )
    """
    How far along x each waypoint moves the gripper, relative to the one before.
    """

    def seed_joint_state(self, *, robot: BenchmarkRobot) -> dict[str, float]:
        return robot.default_joint_state

    def build_motion_statechart(self, *, robot: BenchmarkRobot) -> Statechart:
        tip = robot.get_kinematic_structure_entity(name="r_gripper_tool_frame")
        stages = []
        for offset in self.waypoint_offsets:
            instant_steps = [
                self._nested(step=CheckTickCount(threshold=-1))
                for _ in range(self.instant_steps_per_waypoint)
            ]
            waypoint = CartesianPose(
                kinematic_chain=KinematicChain(
                    root=robot.get_kinematic_structure_entity(name="base_footprint"),
                    tip=tip,
                ),
                goal_pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
                    pos_x=offset, reference_frame=tip
                ),
            )
            stages.append(
                self._nested(
                    step=Sequence(nodes=instant_steps + [self._nested(step=waypoint)])
                )
            )
        motion_statechart = Statechart(context=robot.api.context)
        motion_statechart.add_node(node=(sequence := Sequence(nodes=stages)))
        motion_statechart.add_node(node=EndMotion.when_true(node=sequence))
        return motion_statechart

    def _nested(self, *, step: StatechartNode) -> Sequence:
        """
        :param step: The node to bury.
        :return: :attr:`nesting_depth` sequences, each holding only the next, with
            `step` in the innermost one.
        """
        for _ in range(self.nesting_depth):
            step = Sequence(nodes=[step])
        return step


BENCHMARK_SCENARIOS: dict[str, type[BenchmarkScenario]] = {
    scenario.name: scenario
    for scenario in (
        CartesianGoalScenario,
        CollisionAvoidanceScenario,
        LongSequenceScenario,
        ApartmentDrivingScenario,
        KitchenPointingScenario,
        DeeplyNestedCascadeScenario,
    )
}
"""
Every scenario the control loop can be measured on, by name.
"""


# %% running a scenario


@dataclass(kw_only=True)
class IsolatedBenchmarkSession(AbstractContextManager):
    """
    Gives one measurement a ros node and a symbol graph of its own.

    A pytest run gets both from its fixtures; a script has to build them itself.
    """

    node_name: str = "giskard"
    """
    Name of the ros node the measured Giskard runs on.
    """

    _class_diagram: ClassDiagram | None = field(init=False, default=None)
    """
    The class diagram backing the symbol graph of this session.
    """

    def __enter__(self) -> IsolatedBenchmarkSession:
        SymbolGraph.clear()
        self._class_diagram = ClassDiagram(
            classes=recursive_subclasses(Symbol) + [World],
            introspector=DescriptorAwareIntrospector(),
        )
        SymbolGraph(_class_diagram=self._class_diagram)
        background_node.init_node(self.node_name)
        return self

    def __exit__(self, exception_type, exception, traceback) -> None:
        background_node.shutdown()
        SymbolGraph.clear()
        self._class_diagram.clear()


@dataclass(kw_only=True)
class ScenarioRunner:
    """
    Sets a scenario up, measures its motion and takes the robot down again.
    """

    plotter_mode: PlotterMode = PlotterMode.PLAIN
    """
    Whether Giskard records the trajectory of the motion while it is measured.
    """

    target_frequency: float = 100.0
    """
    Frequency the controller is discretized for, in hertz.
    """

    python_profiler: cProfile.Profile | None = None
    """
    Records which python functions the measured motion spends its time in.

    It is only active while the motion runs, so that building the world and loading its
    meshes cannot drown out the control loop.
    """

    def run(self, *, scenario: BenchmarkScenario) -> CallTreeProfile:
        """
        Measure one motion of the given scenario on a freshly built robot.

        :param scenario: The scenario whose motion is measured.
        :return: The call tree recorded while the motion ran.
        """
        robot = BenchmarkRobot(target_frequency=self.target_frequency)
        try:
            robot.teleport_to_configuration(
                joint_state=scenario.seed_joint_state(robot=robot)
            )
            scenario.prepare(robot=robot)
            motion_statechart = scenario.build_motion_statechart(robot=robot)
            profiler = ControlLoopProfiler(
                scenario_name=scenario.name, control_dt=robot.control_delta_time
            )
            with profiler:
                self._execute(robot=robot, motion_statechart=motion_statechart)
            return profiler.profile
        finally:
            robot.close()

    def _execute(self, *, robot: BenchmarkRobot, motion_statechart: Statechart) -> None:
        """
        Run the motion, with the python profiler active if one was given.

        :param robot: The robot the motion is executed on.
        :param motion_statechart: The motion that is executed.
        """
        robot.api.run_options = [self.plotter_mode.debug_output.to_run_options()]
        if self.python_profiler is None:
            robot.api.compile(statechart=motion_statechart)
            robot.api.execute()
            return
        self.python_profiler.enable()
        try:
            robot.api.compile(statechart=motion_statechart)
            robot.api.execute()
        finally:
            self.python_profiler.disable()
