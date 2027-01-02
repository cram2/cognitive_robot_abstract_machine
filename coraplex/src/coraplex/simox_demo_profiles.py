"""Robot and scene settings for the Simox carton demonstrations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from math import pi
from pathlib import Path

import trimesh
from typing_extensions import TYPE_CHECKING

from coraplex.external_interfaces.simox_grasp_planner import SimoxConfiguration
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.adapters.package_resolver import SearchPathFileResolver
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.datastructures.definitions import (
    GripperState,
    StaticJointState,
)
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.stretch import Stretch
from semantic_digital_twin.robots.tiago import Tiago, TiagoJoint
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.semantic_annotations.semantic_annotations import Cereal, Milk
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale

if TYPE_CHECKING:
    from semantic_digital_twin.robots.robot_parts import AbstractRobot

# %% Model selection and calibration


class Carton(StrEnum):
    """The solid test objects in the tabletop and apartment scenes."""

    CEREAL = "cereal"
    MILK = "milk"

    @property
    def annotation(self) -> type[Cereal] | type[Milk]:
        """Return the semantic type used by the manipulation actions."""
        return Cereal if self is Carton.CEREAL else Milk


class DemoRobot(StrEnum):
    """Simulation scenes paired with portable Simox robot XML bundles."""

    PR2 = "pr2"
    TRACY = "tracy"
    TIAGO = "tiago"
    STRETCH = "stretch"

    @property
    def annotation(self) -> type[AbstractRobot]:
        """Return the semantic robot type for this scene."""
        return {
            DemoRobot.PR2: PR2,
            DemoRobot.TRACY: Tracy,
            DemoRobot.TIAGO: Tiago,
            DemoRobot.STRETCH: Stretch,
        }[self]

    def grasp_configuration(self, *, robot_model_path: Path) -> SimoxConfiguration:
        """Use the grasp frame of the matching portable robot bundle."""
        if self is DemoRobot.PR2:
            return SimoxConfiguration.from_pr2_model(robot_model_path=robot_model_path)
        if self is DemoRobot.TRACY:
            calibration = TracyGraspFrame.from_json(
                payload=json.loads(
                    robot_model_path.with_name("assets.json").read_text()
                )
            ).tool_transform
        elif self is DemoRobot.TIAGO:
            grasp_point = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                yaw=pi / 2
            )
            tool = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                pitch=-1.5708
            )
            calibration = grasp_point.inverse() @ tool
        else:
            world = self.stretch_description(
                robot_model_path=robot_model_path
            ).create_world()
            offset = world.compute_forward_kinematics_np(
                root=world.get_body_by_name(name="r_gripper_gcp"),
                tip=world.get_body_by_name(name="link_grasp_center"),
            )
            calibration = HomogeneousTransformationMatrix3Dimensional(data=offset)
        return SimoxConfiguration(
            robot_model_path=robot_model_path,
            end_effector_name="r_gripper",
            simox_T_tool=calibration,
        )

    @staticmethod
    def stretch_description(*, robot_model_path: Path) -> URDFParser:
        """Use the URDF colocated with the portable Stretch XML."""
        return URDFParser.from_file(
            file_path=str(robot_model_path.with_suffix(".urdf")),
            path_resolver=SearchPathFileResolver(
                root_directories=[str(robot_model_path.parent)]
            ),
            use_visual_as_collision_backup=Stretch.uses_visual_as_collision_backup,
        )


@dataclass(kw_only=True)
class TracyGraspFrame:
    """Location of the Simox grasp point in the gripper base frame."""

    x: float = 0.0
    """Forward offset in metres."""
    y: float = 0.0
    """Lateral offset in metres."""
    z: float = 0.095
    """Height in metres for the original portable bundle."""
    tool_height: float = 0.144
    """Tool centre height in the same frame, in metres."""

    @classmethod
    def from_json(cls, *, payload: dict[str, list[float]]) -> TracyGraspFrame:
        """Read the grasp point recorded alongside the portable XML."""
        if "simox_gcp_in_gripper_base_m" not in payload:
            return cls()
        x, y, z = payload["simox_gcp_in_gripper_base_m"]
        return cls(x=x, y=y, z=z)

    @property
    def tool_transform(self) -> HomogeneousTransformationMatrix3Dimensional:
        """Return the tool frame relative to the Simox grasp point."""
        return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=-self.x, y=-self.y, z=self.tool_height - self.z
        )


# %% Tabletop scenes


@dataclass(kw_only=True)
class Tabletop:
    """Geometry of a table and the carton pickup position, in metres."""

    top: float
    """Height of the top surface."""
    width: float
    """Extent along world x."""
    length: float
    """Extent along world y."""
    x: float
    """Centre along world x."""
    y: float
    """Centre along world y."""
    pickup_x: float
    """Carton x coordinate."""
    pickup_y: float
    """Carton y coordinate."""
    thickness: float = 0.04
    """Thickness of the collision box."""

    def spawn(self, *, world: World) -> None:
        """Add the support surface to the collision scene."""
        BodySpecification.box(
            name="table", scale=Scale(x=self.width, y=self.length, z=self.thickness)
        ).spawn(
            world=world,
            parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=self.x, y=self.y, z=self.top - self.thickness / 2
            ),
        )


@dataclass(kw_only=True)
class TabletopScene:
    """Build the selected robot's single-carton collision scene."""

    robot: DemoRobot
    """Robot model and semantic annotation."""
    robot_model_path: Path
    """Location of the Simox model and any colocated URDF."""
    carton: Carton
    """Which carton to place on the support surface."""
    mesh_path: str
    """Resolved carton mesh in metres."""
    clearance_above_table: float = 0.001
    """Gap between the mesh bottom and support surface."""

    def build(self) -> World:
        """Add a robot, support surface and carton's initial pose."""
        if self.robot is DemoRobot.TRACY:
            robot = Tracy.from_description()
            world = robot.root.space
            table_top = robot.table.top_z
            pickup_x, pickup_y = 0.55, -0.20
        else:
            world = World.create_with_root_body()
            table = self.spawn_mobile_scene(world=world)
            table_top, pickup_x, pickup_y = table.top, table.pickup_x, table.pickup_y
        bottom = float(trimesh.load_mesh(self.mesh_path, process=False).bounds[0, 2])
        SemanticAnnotationWithRootSpecification(
            name=self.carton.value,
            semantic_annotation_type=self.carton.annotation,
            root_specification=BodySpecification.mesh(
                name=self.carton.value, filename=self.mesh_path
            ),
        ).spawn(
            world=world,
            parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=pickup_x,
                y=pickup_y,
                z=table_top - bottom + self.clearance_above_table,
            ),
        )
        return world

    def spawn_mobile_scene(self, *, world: World) -> Tabletop:
        """Add the mobile robot with its simulation gripper and table geometry."""
        if self.robot is DemoRobot.TIAGO:
            robot = RobotSpecification(semantic_annotation_type=Tiago).spawn(
                world=world
            )
            self.configure_tiago_gripper(robot=robot, world=world)
            table = Tabletop(
                top=0.76,
                width=0.55,
                length=0.70,
                x=0.76,
                y=-0.23,
                pickup_x=0.60,
                pickup_y=-0.24,
            )
        else:
            parser = self.robot.stretch_description(
                robot_model_path=self.robot_model_path
            )
            robot = RobotSpecification(
                semantic_annotation_type=Stretch, description_parser=parser
            ).spawn(world=world)
            [arm] = robot.all_arms
            opening = arm.end_effector.get_joint_state_by_type(
                state_type=GripperState.OPEN
            )
            opening.target_values = [0.25] * len(opening.connections)
            table = Tabletop(
                top=0.68,
                width=0.52,
                length=0.42,
                x=0.0,
                y=-0.72,
                pickup_x=-0.0214,
                pickup_y=-0.60,
            )
        table.spawn(world=world)
        return table

    @staticmethod
    def configure_tiago_gripper(*, robot: Tiago, world: World) -> None:
        """Use the coupled gripper driver and the table-safe parked arm pose."""
        right_arm = robot.get_right_arm_if_specified()
        driver = world.get_connection_by_name(name=TiagoJoint.RIGHT_GRIPPER_FINGER)
        for state_type, target in ((GripperState.OPEN, 0.0), (GripperState.CLOSE, 0.8)):
            state = right_arm.end_effector.get_joint_state_by_type(
                state_type=state_type
            )
            state.connections = [driver]
            state.target_values = [target]
        left_arm = robot.get_left_arm_if_specified()
        parked = left_arm.get_joint_state_by_type(state_type=StaticJointState.PARK)
        shoulder = world.get_connection_by_name(name=TiagoJoint.LEFT_ARM_2)
        parked.target_values[parked.connections.index(shoulder)] = -0.55
