"""
The DAiSy dual-arm robot: its semantic parts, joint names, controllers and griplink
grippers.
"""

from __future__ import annotations

# %% Imports
import os
from abc import ABC
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from importlib.resources import files
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from typing_extensions import Self

from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidCollisionBetweenGroups,
    AvoidExternalCollisions,
    AvoidSelfCollisions,
)
from semantic_digital_twin.adapters.srdf import CollisionSRDF
from semantic_digital_twin.datastructures.camera_model import FieldOfViewCameraModel
from semantic_digital_twin.datastructures.definitions import (
    GripperState,
    JointName,
    StaticJointState,
)
from semantic_digital_twin.datastructures.field_of_view import FieldOfView
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.griplink_gripper import (
    GriplinkCommand,
    GriplinkEndpoint,
    GriplinkGripper,
)
from semantic_digital_twin.robots.robot_part_mixins import (
    HasLeftRightArm,
    HasTwoFingers,
    TGenericEndEffector,
)
from semantic_digital_twin.robots.robot_parts import (
    AbstractRobot,
    Arm,
    EndEffector,
    Finger,
    RobotCamera,
    ServoedRobotPart,
)
from semantic_digital_twin.world_description.connection_properties import (
    JointDrive,
    ServoGains,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

# %% Robot parts


class DAiSyController(StrEnum):
    """
    The ros2_control controllers of the DAiSy, as its controller manager names them.
    """

    LEFT_FORWARD_VELOCITY = "left_forward_velocity_controller"
    """
    Commands the joint velocities of the left arm.
    """

    RIGHT_FORWARD_VELOCITY = "right_forward_velocity_controller"
    """
    Commands the joint velocities of the right arm.
    """


class DAiSyJoint(JointName):
    """
    Names of the DAiSy's commandable connections, as spelled in its URDF.

    Members are usable wherever a connection name is expected, so a configuration keyed
    by them stays a plain mapping of names to positions.
    """

    LEFT_SHOULDER_PAN = "left_shoulder_pan_joint"
    LEFT_SHOULDER_LIFT = "left_shoulder_lift_joint"
    LEFT_ELBOW = "left_elbow_joint"
    LEFT_WRIST_1 = "left_wrist_1_joint"
    LEFT_WRIST_2 = "left_wrist_2_joint"
    LEFT_WRIST_3 = "left_wrist_3_joint"
    LEFT_GRIPPER_FINGER = "left_gripper_finger_joint"
    LEFT_GRIPPER_RIGHT_FINGER = "left_gripper_right_finger_joint"

    RIGHT_SHOULDER_PAN = "right_shoulder_pan_joint"
    RIGHT_SHOULDER_LIFT = "right_shoulder_lift_joint"
    RIGHT_ELBOW = "right_elbow_joint"
    RIGHT_WRIST_1 = "right_wrist_1_joint"
    RIGHT_WRIST_2 = "right_wrist_2_joint"
    RIGHT_WRIST_3 = "right_wrist_3_joint"
    RIGHT_GRIPPER_FINGER = "right_gripper_finger_joint"
    RIGHT_GRIPPER_RIGHT_FINGER = "right_gripper_right_finger_joint"


@dataclass(eq=False, kw_only=True)
class DAiSyLeftGripperLeftFinger(Finger):
    """
    The left finger of the DAiSy's left gripper.
    """

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_gripper_left_finger_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_gripper_left_finger_tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class DAiSyLeftGripperRightFinger(Finger):
    """
    The right finger of the DAiSy's left gripper.
    """

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_gripper_right_finger_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_gripper_right_finger_tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class DAiSyRightGripperLeftFinger(Finger):
    """
    The left finger of the DAiSy's right gripper.
    """

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_gripper_left_finger_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_gripper_left_finger_tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class DAiSyRightGripperRightFinger(Finger):
    """
    The right finger of the DAiSy's right gripper.
    """

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_gripper_right_finger_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_gripper_right_finger_tip_link"
            ),
        )


# %% what drives DAiSy's joints in a physical simulation


@dataclass(eq=False, kw_only=True)
class DAiSyGripper(GriplinkGripper, ServoedRobotPart, ABC):
    """
    A WEISS WPG 300-120 gripper of DAiSy, whose fingers are driven by a position servo
    in a physical simulation.
    """

    @property
    def approach_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.Z(reference_frame=self.tool_frame)

    @property
    def closing_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.X(reference_frame=self.tool_frame)

    @property
    def drive_of_each_joint(self) -> dict[str, JointDrive]:
        """
        Every finger joint, driven alike.
        """
        # No tuned reference model of this gripper exists; these are the gains of the
        # parallel jaw in robosimstudio's DAiSy cable demo.
        finger_drive = JointDrive(
            gains=ServoGains(stiffness=2000.0, damping=40.0, torque_limit=100.0),
            armature=0.01,
            joint_damping=5.0,
        )
        return {
            connection.name.name: finger_drive for connection in self.active_connections
        }

    @classproperty
    def holds_its_own_weight(cls) -> bool:
        """
        Unlike :attr:`ServoedRobotPart.holds_its_own_weight`, a physical simulation
        carries the weight of the gripper's bodies.
        """
        return True


@dataclass(eq=False, kw_only=True)
class DAiSyArm(Arm[TGenericEndEffector], ServoedRobotPart, ABC):
    """
    A UR5 arm of DAiSy, servoed in a physical simulation like MuJoCo Menagerie's
    ``universal_robots_ur5e``, whose link lengths match the UR5's.
    """

    @property
    def drive_of_each_joint(self) -> dict[str, JointDrive]:
        """
        Menagerie's ``size3`` actuators for the shoulder and elbow joints, its ``size1``
        actuators for the wrist joints.
        """
        large = JointDrive(
            gains=ServoGains(stiffness=2000.0, damping=400.0, torque_limit=150.0),
            armature=0.1,
        )
        small = JointDrive(
            gains=ServoGains(stiffness=500.0, damping=100.0, torque_limit=28.0),
            armature=0.1,
        )
        drive_by_unprefixed_name = {
            "shoulder_pan_joint": large,
            "shoulder_lift_joint": large,
            "elbow_joint": large,
            "wrist_1_joint": small,
            "wrist_2_joint": small,
            "wrist_3_joint": small,
        }
        return {
            connection.name.name: drive_by_unprefixed_name[
                connection.name.name.removeprefix("left_").removeprefix("right_")
            ]
            for connection in self.active_connections
        }

    @classproperty
    def holds_its_own_weight(cls) -> bool:
        """
        Unlike :attr:`ServoedRobotPart.holds_its_own_weight`, a physical simulation
        carries the weight of the arm's bodies.
        """
        return True


# %% grippers and arms


@dataclass(eq=False, kw_only=True)
class DAiSyLeftGripper(
    DAiSyGripper,
    HasTwoFingers[DAiSyLeftGripperLeftFinger, DAiSyLeftGripperRightFinger],
):
    """
    The gripper at the end of DAiSy's left arm.
    """

    @classproperty
    def griplink_endpoints(cls) -> Mapping[GripperState, GriplinkEndpoint]:
        """
        Griplink action server endpoints of the left gripper, by the state each
        commands.
        """
        return {
            GripperState.OPEN: GriplinkEndpoint(
                action_topic="/left_gripper/release", command=GriplinkCommand.RELEASE
            ),
            GripperState.CLOSE: GriplinkEndpoint(
                action_topic="/left_gripper/grip", command=GriplinkCommand.GRIP
            ),
            GripperState.FLEXCLOSE: GriplinkEndpoint(
                action_topic="/left_gripper/flexgrip", command=GriplinkCommand.FLEXGRIP
            ),
            GripperState.FLEXOPEN: GriplinkEndpoint(
                action_topic="/left_gripper/flexrelease",
                command=GriplinkCommand.FLEXRELEASE,
            ),
        }

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        """
        The gripper stands open with its fingers at the start of their travel and closed
        where the facing surfaces of their tips meet, 28 mm along it; further travel
        carries the fingers past each other.
        """
        left_gripper_joints = [
            self._world.get_connection_by_name(name=DAiSyJoint.LEFT_GRIPPER_FINGER),
        ]

        gripper_open = JointState.from_mapping(
            name=PrefixedName(name="left_gripper_open", prefix=self.name.name),
            mapping=dict(zip(left_gripper_joints, [0.0])),
            state_type=GripperState.OPEN,
        )

        gripper_close = JointState.from_mapping(
            name=PrefixedName(name="left_gripper_close", prefix=self.name.name),
            mapping=dict(zip(left_gripper_joints, [0.028])),
            state_type=GripperState.CLOSE,
        )
        return [gripper_open, gripper_close]

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_gripper_base_link"
            ),
            tool_frame=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_gripper_tool_frame"
            ),
        )


@dataclass(eq=False, kw_only=True)
class DAiSyRightGripper(
    DAiSyGripper,
    HasTwoFingers[DAiSyRightGripperLeftFinger, DAiSyRightGripperRightFinger],
):
    """
    The gripper at the end of DAiSy's right arm.
    """

    @classproperty
    def griplink_endpoints(cls) -> Mapping[GripperState, GriplinkEndpoint]:
        """
        Griplink action server endpoints of the right gripper, by the state each
        commands.
        """
        return {
            GripperState.OPEN: GriplinkEndpoint(
                action_topic="/right_gripper/release", command=GriplinkCommand.RELEASE
            ),
            GripperState.CLOSE: GriplinkEndpoint(
                action_topic="/right_gripper/grip", command=GriplinkCommand.GRIP
            ),
            GripperState.FLEXCLOSE: GriplinkEndpoint(
                action_topic="/right_gripper/flexgrip", command=GriplinkCommand.FLEXGRIP
            ),
            GripperState.FLEXOPEN: GriplinkEndpoint(
                action_topic="/right_gripper/flexrelease",
                command=GriplinkCommand.FLEXRELEASE,
            ),
        }

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        """
        The gripper stands open with its fingers at the start of their travel and closed
        where the facing surfaces of their tips meet, 28 mm along it; further travel
        carries the fingers past each other.
        """
        right_gripper_joints = [
            self._world.get_connection_by_name(name=DAiSyJoint.RIGHT_GRIPPER_FINGER),
        ]

        gripper_open = JointState.from_mapping(
            name=PrefixedName(name="right_gripper_open", prefix=self.name.name),
            mapping=dict(zip(right_gripper_joints, [0.0])),
            state_type=GripperState.OPEN,
        )

        gripper_close = JointState.from_mapping(
            name=PrefixedName(name="right_gripper_close", prefix=self.name.name),
            mapping=dict(zip(right_gripper_joints, [0.028])),
            state_type=GripperState.CLOSE,
        )

        return [gripper_open, gripper_close]

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_gripper_base_link"
            ),
            tool_frame=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_gripper_tool_frame"
            ),
        )


@dataclass(eq=False, kw_only=True)
class DAiSyLeftArm(DAiSyArm[DAiSyLeftGripper]):
    """
    DAiSy's left UR5 arm.
    """

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        connections = self.active_connections
        arm_park = JointState.from_mapping(
            name=PrefixedName(name="left_arm_park", prefix=self.name.name),
            mapping=dict(
                zip(
                    connections,
                    [
                        -1.84,  # left_shoulder_pan_joint
                        -1.94,  # left_shoulder_lift_joint
                        1.81,  # left_elbow_joint
                        -1.45,  # left_wrist_1_joint
                        -1.60,  # left_wrist_2_joint
                        -3.40,  # left_wrist_3_joint
                    ],
                )
            ),
            state_type=StaticJointState.PARK,
        )
        return [arm_park]

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="table_center"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_wrist_3_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class DAiSyRightArm(DAiSyArm[DAiSyRightGripper]):
    """
    DAiSy's right UR5 arm.
    """

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        connections = self.active_connections
        arm_park = JointState.from_mapping(
            name=PrefixedName(name="right_arm_park", prefix=self.name.name),
            mapping=dict(
                zip(
                    connections,
                    [
                        1.19,  # right_shoulder_pan_joint
                        -1.00,  # right_shoulder_lift_joint
                        -1.90,  # right_elbow_joint
                        -1.81,  # right_wrist_1_joint
                        1.56,  # right_wrist_2_joint
                        0.40,  # right_wrist_3_joint
                    ],
                )
            ),
            state_type=StaticJointState.PARK,
        )
        return [arm_park]

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="table_center"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_wrist_3_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class DAiSyCamera(RobotCamera[FieldOfViewCameraModel]):
    """
    DAiSy does not currently have a dedicated camera.

    Setup a fake camera link in URDF to satisfy SemDT
    """

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=cls.create_optical_body(
                mounting_body=robot_root._world.get_body_in_branch_by_name(
                    branch_root=robot_root, name="camera_link"
                ),
                parent_T_optical=HomogeneousTransformationMatrix3Dimensional(),
            ),
            camera_model=FieldOfViewCameraModel(
                angular_extent=FieldOfView(horizontal_angle=1.047, vertical_angle=0.785)
            ),
            minimal_height=1.4,
            maximal_height=1.4,
            default_camera=True,
        )


@dataclass(eq=False, kw_only=True)
class DAiSy(AbstractRobot, HasLeftRightArm[DAiSyLeftArm, DAiSyRightArm]):
    """
    Represents two UR5 Arms mounted on a table.

    The arms are equipped with WEISS WPG 300-120 grippers
    """

    @classmethod
    def get_ros_file_path(cls) -> str:
        return "package://iai_daisy_description/robots/daisy.urdf.xacro"

    @classmethod
    def _get_root_body_name(cls) -> str:
        return "table"

    def _setup_collision_rules(self) -> None:
        srdf_path = os.path.join(
            Path(files("semantic_digital_twin")).parent.parent,
            "resources",
            "collision_configs",
            "daisy.srdf",
        )
        self._world.collision_manager.add_ignore_collision_rule(
            rule=CollisionSRDF(srdf_file=Path(srdf_path)).load_self_collision_matrix(
                world=self._world
            )
        )

        forearm_gripper_collision_body_pairs = [
            ("left_forearm_link", "left_gripper_wrist_collision_cylinder_link"),
            ("right_forearm_link", "right_gripper_wrist_collision_cylinder_link"),
            ("right_forearm_link", "right_gripper_side_cylinder_link"),
            ("right_forearm_link", "left_gripper_side_cylinder_link"),
        ]
        self._world.collision_manager.extend_default_rules(
            rules=[
                AvoidExternalCollisions(
                    buffer_zone_distance=0.05, violated_distance=0.0, robot=self
                ),
                AvoidSelfCollisions(
                    buffer_zone_distance=0.03,
                    violated_distance=0.0,
                    robot=self,
                ),
                *(
                    AvoidCollisionBetweenGroups(
                        buffer_zone_distance=0.015,
                        violated_distance=0.0,
                        body_group_a=[self._world.get_body_by_name(name=forearm_name)],
                        body_group_b=[self._world.get_body_by_name(name=gripper_name)],
                    )
                    for forearm_name, gripper_name in forearm_gripper_collision_body_pairs
                ),
            ]
        )

    def _setup_velocity_limits(self):
        self.tighten_dof_velocity_limits_proportionally(maximum_velocity=0.2)

    @property
    def all_end_effectors(self) -> list[EndEffector]:
        return [self.left_arm.end_effector, self.right_arm.end_effector]
