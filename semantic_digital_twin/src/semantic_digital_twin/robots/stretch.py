"""
The Hello Robot Stretch: its topics, joints, gripper, arm, cameras and other robot
parts.
"""

from __future__ import annotations

# %% Imports
import os
from collections import defaultdict
from dataclasses import dataclass, field
from enum import StrEnum
from importlib.resources import files
from pathlib import Path

import numpy as np
from typing_extensions import Self

from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.adapters.sensors.lidar import Lidar, LidarSource
from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidExternalCollisions,
)
from semantic_digital_twin.collision_checking.collision_srdf import CollisionSRDF
from semantic_digital_twin.datastructures.definitions import (
    JointName,
    GripperState,
    StaticJointState,
    TorsoState,
)
from semantic_digital_twin.datastructures.camera_model import FieldOfViewCameraModel
from semantic_digital_twin.datastructures.field_of_view import FieldOfView
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.datastructures.scan_pattern import ScanPattern
from semantic_digital_twin.robots.robot_part_mixins import (
    HasNeck,
    HasLidar,
    HasOneArm,
    HasTorso,
    HasMobileBase,
    HasTwoFingers,
)
from semantic_digital_twin.robots.robot_parts import (
    AbstractRobot,
    Arm,
    RobotCamera,
    Finger,
    Neck,
    Torso,
    MobileBase,
    EndEffector,
)
from krrood_spatial_math.spatial_types import Vector3Dimensional
from semantic_digital_twin.world_description.connections import (
    ActiveConnection,
    DifferentialDrive,
)
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

# %% Robot parts


class StretchTopic(StrEnum):
    """
    Topics the Stretch publishes the state of its parts on, where it does not follow the
    conventional name.
    """

    ODOMETRY = "odom"
    """
    The topic the mobile base reports its odometry on.
    """


class StretchJoint(JointName):
    """
    Names of the Stretch's commandable connections, as spelled in its URDF.

    Members are usable wherever a connection name is expected, so a configuration keyed by
    them stays a plain mapping of names to positions.

    ..note:: The two drive wheels are members because the standalone interface registers
        them alongside the arm and head joints.
    """

    LIFT = "joint_lift"
    ARM_L0 = "joint_arm_l0"
    ARM_L1 = "joint_arm_l1"
    ARM_L2 = "joint_arm_l2"
    ARM_L3 = "joint_arm_l3"
    WRIST_YAW = "joint_wrist_yaw"
    WRIST_PITCH = "joint_wrist_pitch"
    WRIST_ROLL = "joint_wrist_roll"

    GRIPPER_LEFT_FINGER = "joint_gripper_finger_left"
    GRIPPER_RIGHT_FINGER = "joint_gripper_finger_right"

    HEAD_PAN = "joint_head_pan"
    HEAD_TILT = "joint_head_tilt"

    LEFT_WHEEL = "joint_left_wheel"
    RIGHT_WHEEL = "joint_right_wheel"


@dataclass(eq=False, kw_only=True)
class StretchLeftFinger(Finger):
    """
    The left finger of the Stretch's gripper.
    """

    def setup_hardware_interfaces(self):
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="link_gripper_finger_left"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="link_gripper_fingertip_left"
            ),
        )


@dataclass(eq=False, kw_only=True)
class StretchRightFinger(Finger):
    """
    The right finger of the Stretch's gripper.
    """

    def setup_hardware_interfaces(self):
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="link_gripper_finger_right"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="link_gripper_fingertip_right"
            ),
        )


@dataclass(eq=False, kw_only=True)
class StretchGripper(EndEffector, HasTwoFingers[StretchLeftFinger, StretchRightFinger]):
    """
    The two-fingered gripper at the end of the Stretch's arm.
    """

    @classproperty
    def fingers_are_modelled_like_the_real_ones(cls) -> bool:
        return False

    def setup_hardware_interfaces(self):
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        gripper_joints = self.active_connections

        gripper_open = JointState.from_mapping(
            name=PrefixedName(name="gripper_open", prefix=self.name.name),
            mapping=dict(zip(gripper_joints, [0.109, 0.109])),
            state_type=GripperState.OPEN,
        )

        gripper_close = JointState.from_mapping(
            name=PrefixedName(name="gripper_close", prefix=self.name.name),
            mapping=dict(zip(gripper_joints, [-0.067, -0.067])),
            state_type=GripperState.CLOSE,
        )

        return [gripper_open, gripper_close]

    @property
    def approach_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.X(reference_frame=self.tool_frame)

    @property
    def closing_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.Y(reference_frame=self.tool_frame)

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="link_straight_gripper"
            ),
            tool_frame=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="link_grasp_center"
            ),
        )


@dataclass(eq=False, kw_only=True)
class StretchArm(Arm[StretchGripper]):
    """
    The telescoping arm of the Stretch, ending in its gripper.
    """

    def setup_hardware_interfaces(self):
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        arm_park = JointState.from_mapping(
            name=PrefixedName(name="arm_park", prefix=self.name.name),
            mapping={
                self._world.get_connection_by_name(name=StretchJoint.LIFT): 0.65,
                self._world.get_connection_by_name(name=StretchJoint.ARM_L3): 0.0,
                self._world.get_connection_by_name(name=StretchJoint.ARM_L2): 0.0,
                self._world.get_connection_by_name(name=StretchJoint.ARM_L1): 0.0,
                self._world.get_connection_by_name(name=StretchJoint.ARM_L0): 0.0,
            },
            state_type=StaticJointState.PARK,
        )

        return [arm_park]

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="link_lift"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="link_wrist_roll"
            ),
        )


@dataclass(eq=False, kw_only=True)
class StretchCameraColor(RobotCamera[FieldOfViewCameraModel]):
    """
    Camera attached to its robot model's optical frame.
    """

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        """
        Attach the camera to the optical frame below the supplied robot root.

        :param robot_root: Root of the robot branch containing the optical frame.
        :return: Camera configured for the model's optical frame.
        """
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="camera_color_optical_frame"
            ),
            minimal_height=1.322,
            maximal_height=1.322,
            camera_model=FieldOfViewCameraModel(
                angular_extent=FieldOfView(
                    horizontal_angle=0.99483, vertical_angle=0.75049
                )
            ),
            default_camera=True,
        )


@dataclass(eq=False, kw_only=True)
class StretchCameraDepth(RobotCamera[FieldOfViewCameraModel]):
    """
    Camera attached to its robot model's optical frame.
    """

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        """
        Attach the camera to the optical frame below the supplied robot root.

        :param robot_root: Root of the robot branch containing the optical frame.
        :return: Camera configured for the model's optical frame.
        """
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="camera_depth_optical_frame"
            ),
            minimal_height=1.307,
            maximal_height=1.307,
            camera_model=FieldOfViewCameraModel(
                angular_extent=FieldOfView(
                    horizontal_angle=0.99483, vertical_angle=0.75049
                )
            ),
        )


@dataclass(eq=False, kw_only=True)
class StretchCameraInfra1(RobotCamera[FieldOfViewCameraModel]):
    """
    Camera attached to its robot model's optical frame.
    """

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        """
        Attach the camera to the optical frame below the supplied robot root.

        :param robot_root: Root of the robot branch containing the optical frame.
        :return: Camera configured for the model's optical frame.
        """
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="camera_infra1_optical_frame"
            ),
            minimal_height=1.307,
            maximal_height=1.307,
            camera_model=FieldOfViewCameraModel(
                angular_extent=FieldOfView(
                    horizontal_angle=0.99483, vertical_angle=0.75049
                )
            ),
        )


@dataclass(eq=False, kw_only=True)
class StretchCameraInfra2(RobotCamera[FieldOfViewCameraModel]):
    """
    Camera attached to its robot model's optical frame.
    """

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        """
        Attach the camera to the optical frame below the supplied robot root.

        :param robot_root: Root of the robot branch containing the optical frame.
        :return: Camera configured for the model's optical frame.
        """
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="camera_infra2_optical_frame"
            ),
            minimal_height=1.257,
            maximal_height=1.257,
            camera_model=FieldOfViewCameraModel(
                angular_extent=FieldOfView(
                    horizontal_angle=0.99483, vertical_angle=0.75049
                )
            ),
        )


@dataclass(eq=False, kw_only=True)
class StretchNeck(
    Neck[
        StretchCameraColor,
        StretchCameraDepth,
        StretchCameraInfra1,
        StretchCameraInfra2,
    ],
):
    """
    The neck of the Stretch, carrying the cameras in its head.
    """

    def setup_hardware_interfaces(self):
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="link_head"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="link_head_tilt"
            ),
        )


@dataclass(eq=False, kw_only=True)
class StretchTorso(Torso, HasNeck[StretchNeck], HasOneArm[StretchArm]):
    """
    The torso of the Stretch, carrying its arm and its neck.
    """

    def setup_hardware_interfaces(self):
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        torso_joint = self.active_connections
        torso_low = JointState.from_mapping(
            name=PrefixedName(name="torso_low", prefix=self.name.name),
            mapping=dict(zip(torso_joint, [0.0])),
            state_type=TorsoState.LOW,
        )

        torso_mid = JointState.from_mapping(
            name=PrefixedName(name="torso_mid", prefix=self.name.name),
            mapping=dict(zip(torso_joint, [0.5])),
            state_type=TorsoState.MID,
        )

        torso_high = JointState.from_mapping(
            name=PrefixedName(name="torso_high", prefix=self.name.name),
            mapping=dict(zip(torso_joint, [1])),
            state_type=TorsoState.HIGH,
        )

        return [torso_low, torso_mid, torso_high]

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="link_mast"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="link_lift"
            ),
        )


@dataclass(eq=False, kw_only=True)
class StretchBaseLidar(Lidar):
    """
    The RPLIDAR scanner sweeping the whole floor around the Stretch's base.

    ..note:: The sweep closes a full circle, so its last beam stops one increment short
        of its first rather than repeating it.
    """

    @classmethod
    def from_source(
        cls, *, robot_root: KinematicStructureEntity, source: LidarSource
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="laser"
            ),
            scan_pattern=ScanPattern(
                minimum_angle=-np.pi,
                maximum_angle=np.pi,
                angle_increment=0.005823156330734491,
                minimum_range=0.05,
                maximum_range=12.0,
            ),
            source=source,
        )


@dataclass(eq=False, kw_only=True)
class StretchMobileBase(
    MobileBase[DifferentialDrive],
    HasTorso[StretchTorso],
    HasLidar[StretchBaseLidar],
):
    """
    The differential drive base of the Stretch, with its torso and base lidar.
    """

    @classproperty
    def topic_name(cls) -> str:
        """
        The topic the Stretch publishes the pose of its base on.
        """
        return StretchTopic.ODOMETRY

    full_body_controlled: bool = field(default=True, kw_only=True)

    @classproperty
    def forward_axis(cls) -> Vector3Dimensional:
        return Vector3Dimensional.NEGATIVE_Y()

    def setup_hardware_interfaces(self):
        for joint_name in (StretchJoint.RIGHT_WHEEL, StretchJoint.LEFT_WHEEL):
            connection: ActiveConnection = self._world.get_connection_by_name(
                name=joint_name
            )
            self._world.set_dofs_has_hardware_interface(
                dofs=connection.active_dofs, value=True
            )

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="base_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Stretch(AbstractRobot, HasMobileBase[StretchMobileBase]):
    """
    The Stretch 2 robot by Hello Robot.

    https://teal-blue-zpt3.squarespace.com/stretch-2
    """

    @classmethod
    def get_ros_file_path(cls) -> str:
        return "package://stretch_description/urdf/stretch_from_our_robot.urdf"

    @classmethod
    def _get_root_body_name(cls) -> str:
        return "base_link"

    def _setup_collision_rules(self) -> None:
        srdf_path = os.path.join(
            Path(files("semantic_digital_twin")).parent.parent,
            "resources",
            "collision_configs",
            "stretch.srdf",
        )
        self._world.collision_manager.add_ignore_collision_rule(
            rule=CollisionSRDF(srdf_file=Path(srdf_path)).load_self_collision_matrix(
                world=self._world
            )
        )
        self._world.collision_manager.add_default_rule(
            rule=AvoidExternalCollisions(
                buffer_zone_distance=0.05, violated_distance=0.0, robot=self
            )
        )

    def _setup_velocity_limits(self) -> None:
        """
        Tighten the velocity limit of every 1-DOF connection to 0.1, and those of the
        gripper fingers, the wrist yaw and the head joints to the Stretch's own values;
        replaces :meth:`AbstractRobot._setup_velocity_limits`.
        """
        vel_limits = defaultdict(lambda: 0.1)
        vel_limits[
            self._world.get_connection_by_name(name=StretchJoint.GRIPPER_LEFT_FINGER)
        ] = 0.0067
        vel_limits[
            self._world.get_connection_by_name(name=StretchJoint.GRIPPER_RIGHT_FINGER)
        ] = 0.0067
        vel_limits[self._world.get_connection_by_name(name=StretchJoint.WRIST_YAW)] = (
            0.4
        )
        vel_limits[self._world.get_connection_by_name(name=StretchJoint.HEAD_TILT)] = (
            0.5
        )
        vel_limits[self._world.get_connection_by_name(name=StretchJoint.HEAD_PAN)] = 0.5
        self.tighten_dof_velocity_limits_of_1dof_connections(new_limits=vel_limits)
