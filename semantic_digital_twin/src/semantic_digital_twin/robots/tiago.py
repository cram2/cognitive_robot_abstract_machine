"""
The TIAGo robot: its joints, grippers and other robot parts.
"""

from __future__ import annotations

# %% Imports
import os
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from enum import StrEnum
from importlib.resources import files
from pathlib import Path
from typing_extensions import Self

from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.adapters.mjcf import MJCFParser
from semantic_digital_twin.adapters.sensors.lidar import Lidar, LidarSource
from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidExternalCollisions,
    AvoidSelfCollisions,
)
from semantic_digital_twin.adapters.srdf import CollisionSRDF
from semantic_digital_twin.datastructures.definitions import (
    JointName,
    GripperState,
    StaticJointState,
    TorsoState,
)
from semantic_digital_twin.datastructures.field_of_view import FieldOfView
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.datastructures.scan_pattern import ScanPattern
from semantic_digital_twin.robots.robot_part_mixins import (
    HasLidar,
    HasLeftRightArm,
    HasMobileBase,
    HasNeck,
    HasTorso,
    HasTwoFingers,
)
from semantic_digital_twin.robots.robotiq_85_gripper import (
    HasParallelGripperCommandServer,
)
from semantic_digital_twin.robots.robot_parts import (
    AbstractRobot,
    ServoedRobotPart,
    Arm,
    RobotCamera,
    Finger,
    MobileBase,
    Neck,
    Torso,
    EndEffector,
)
from semantic_digital_twin.datastructures.camera_model import FieldOfViewCameraModel
from semantic_digital_twin.datastructures.camera_resolution import CameraResolution
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.world_description.connection_properties import (
    DriveServos,
    JointDrive,
    ServoGains,
    VelocityServoGains,
)
from semantic_digital_twin.world_description.connections import (
    ActiveConnection,
    ActiveConnection1DOF,
    DifferentialDrive,
)
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

# %% Tiago Odometry topic


class TiagoOdomTopic(StrEnum):
    """
    Names of the topics the Tiago publishes odometry, where it does not
    follow conventional names.
    """

    ODOMETRY = "mobile_base_controller/odom"
    """
    The name of the topic the Tiago publishes its odometry on.
    """


# %% speech recognition topic


class TiagoSpeechRecognitionTopic(StrEnum):
    """
    Names of the topics the Tiago's speech recognition publishes on.
    """

    ANONYMOUS_SPEAKER = "/humans/voices/anonymous_speaker/speech"
    """
    The ROS4HRI topic of the sentences spoken by a voice the Tiago does not tell apart
    from others.
    """


# %% text to speech action server


class TiagoTextToSpeechActionServer(StrEnum):
    """
    Names of the action servers through which the Tiago speaks.
    """

    SAY_SKILL = "/skill/say"
    """
    The ROS4HRI say skill of the Tiago's communication hub.
    """


# %% Robot parts


class TiagoParallelGripperCommandTopic(StrEnum):
    """
    The names the drivers of the Tiago's grippers serve their parallel gripper command
    actions under, one driver per gripper.
    """

    LEFT_GRIPPER = "gripper_left_controller/gripper_cmd"
    RIGHT_GRIPPER = "gripper_right_controller/gripper_cmd"


class TiagoJoint(JointName):
    """
    Names of the Tiago's commandable connections, as spelled in its URDF.

    Members are usable wherever a connection name is expected, so a configuration keyed by
    them stays a plain mapping of names to positions.

    ..note:: Connections that no controller commands, such as the base wheels and the
        gripper's coupled knuckle and inner finger joints, are left out.
    """

    TORSO_LIFT = "torso_lift_joint"
    HEAD_1 = "head_1_joint"
    HEAD_2 = "head_2_joint"

    LEFT_ARM_1 = "arm_left_1_joint"
    LEFT_ARM_2 = "arm_left_2_joint"
    LEFT_ARM_3 = "arm_left_3_joint"
    LEFT_ARM_4 = "arm_left_4_joint"
    LEFT_ARM_5 = "arm_left_5_joint"
    LEFT_ARM_6 = "arm_left_6_joint"
    LEFT_ARM_7 = "arm_left_7_joint"
    LEFT_GRIPPER_FINGER = "gripper_left_finger_joint"

    RIGHT_ARM_1 = "arm_right_1_joint"
    RIGHT_ARM_2 = "arm_right_2_joint"
    RIGHT_ARM_3 = "arm_right_3_joint"
    RIGHT_ARM_4 = "arm_right_4_joint"
    RIGHT_ARM_5 = "arm_right_5_joint"
    RIGHT_ARM_6 = "arm_right_6_joint"
    RIGHT_ARM_7 = "arm_right_7_joint"
    RIGHT_GRIPPER_FINGER = "gripper_right_finger_joint"


@dataclass(eq=False, kw_only=True)
class TiagoLeftThumb(Finger):
    """
    The thumb of the Tiago's left gripper.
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
                branch_root=robot_root, name="gripper_left_base_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="gripper_left_left_inner_finger_pad"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoLeftIndexFinger(Finger):
    """
    The index finger of the Tiago's left gripper.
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
                branch_root=robot_root, name="gripper_left_base_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="gripper_left_right_inner_finger_pad"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoRightThumb(Finger):
    """
    The thumb of the Tiago's right gripper.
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
                branch_root=robot_root, name="gripper_right_base_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="gripper_right_left_inner_finger_pad"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoRightIndexFinger(Finger):
    """
    The index finger of the Tiago's right gripper.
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
                branch_root=robot_root, name="gripper_right_base_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="gripper_right_right_inner_finger_pad"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoGripper(EndEffector, HasParallelGripperCommandServer, ABC):
    """
    A Robotiq gripper of a Tiago, whose joints all follow the one joint its controller
    commands.
    """

    @classproperty
    @abstractmethod
    def finger_joint(cls) -> TiagoJoint:
        """
        The joint the controller commands, which every other joint of the gripper
        mimics.
        """

    @property
    def commanded_connection(self) -> ActiveConnection1DOF:
        return self._world.get_connection_by_name(name=self.finger_joint)

    def setup_hardware_interfaces(self):
        connection: ActiveConnection = self._world.get_connection_by_name(
            name=self.finger_joint
        )
        self._world.set_dofs_has_hardware_interface(
            dofs=connection.active_dofs, value=True
        )

    def setup_joint_states(self) -> list[JointState]:
        """
        The gripper stands open with :attr:`finger_joint` at its lower limit and closed
        with it at its upper limit.
        """
        finger_joint: ActiveConnection1DOF = self._world.get_connection_by_name(
            name=self.finger_joint
        )
        limits = finger_joint.raw_dof.limits

        gripper_open = JointState.from_mapping(
            name=PrefixedName(name=f"{self.name.name}_open", prefix=self.name.name),
            mapping={finger_joint: limits.lower.position},
            state_type=GripperState.OPEN,
        )

        gripper_close = JointState.from_mapping(
            name=PrefixedName(name=f"{self.name.name}_close", prefix=self.name.name),
            mapping={finger_joint: limits.upper.position},
            state_type=GripperState.CLOSE,
        )

        return [gripper_open, gripper_close]

    @property
    def approach_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.X(reference_frame=self.tool_frame)

    @property
    def closing_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.Y(reference_frame=self.tool_frame)


@dataclass(eq=False, kw_only=True)
class TiagoLeftGripper(
    TiagoGripper, HasTwoFingers[TiagoLeftThumb, TiagoLeftIndexFinger]
):
    """
    The left gripper of the Tiago.
    """

    @classproperty
    def finger_joint(cls) -> TiagoJoint:
        return TiagoJoint.LEFT_GRIPPER_FINGER

    @classproperty
    def parallel_gripper_command_topic(cls) -> str:
        return TiagoParallelGripperCommandTopic.LEFT_GRIPPER

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="gripper_left_base_link"
            ),
            tool_frame=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="gripper_left_grasping_frame"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoRightGripper(
    TiagoGripper, HasTwoFingers[TiagoRightThumb, TiagoRightIndexFinger]
):
    """
    The right gripper of the Tiago.
    """

    @classproperty
    def finger_joint(cls) -> TiagoJoint:
        return TiagoJoint.RIGHT_GRIPPER_FINGER

    @classproperty
    def parallel_gripper_command_topic(cls) -> str:
        return TiagoParallelGripperCommandTopic.RIGHT_GRIPPER

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="gripper_right_base_link"
            ),
            tool_frame=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="gripper_right_grasping_frame"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoLeftArm(Arm[TiagoLeftGripper]):
    """
    The left arm of the Tiago, ending in its left gripper.
    """

    def setup_hardware_interfaces(self):
        controlled_joints = [
            TiagoJoint.LEFT_ARM_1,
            TiagoJoint.LEFT_ARM_2,
            TiagoJoint.LEFT_ARM_3,
            TiagoJoint.LEFT_ARM_4,
            TiagoJoint.LEFT_ARM_5,
            TiagoJoint.LEFT_ARM_6,
            TiagoJoint.LEFT_ARM_7,
        ]
        for joint_name in controlled_joints:
            connection: ActiveConnection = self._world.get_connection_by_name(
                name=joint_name
            )
            self._world.set_dofs_has_hardware_interface(
                dofs=connection.active_dofs, value=True
            )

    def setup_joint_states(self) -> list[JointState]:
        arm_park = JointState.from_mapping(
            name=PrefixedName(name="left_arm_park", prefix=self.name.name),
            mapping=dict(
                zip(
                    self.active_connections,
                    [0, -0.8, 1.57, 1.57, -2.0, 1.1, 0.0],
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
                branch_root=robot_root, name="torso_lift_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="arm_left_tool_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoRightArm(Arm[TiagoRightGripper]):
    """
    The right arm of the Tiago, ending in its right gripper.
    """

    def setup_hardware_interfaces(self):
        controlled_joints = [
            TiagoJoint.RIGHT_ARM_1,
            TiagoJoint.RIGHT_ARM_2,
            TiagoJoint.RIGHT_ARM_3,
            TiagoJoint.RIGHT_ARM_4,
            TiagoJoint.RIGHT_ARM_5,
            TiagoJoint.RIGHT_ARM_6,
            TiagoJoint.RIGHT_ARM_7,
        ]
        for joint_name in controlled_joints:
            connection: ActiveConnection = self._world.get_connection_by_name(
                name=joint_name
            )
            self._world.set_dofs_has_hardware_interface(
                dofs=connection.active_dofs, value=True
            )

    def setup_joint_states(self) -> list[JointState]:
        arm_park = JointState.from_mapping(
            name=PrefixedName(name="right_arm_park", prefix=self.name.name),
            mapping=dict(
                zip(
                    self.active_connections,
                    [0, -0.8, 1.57, 1.57, -2.0, 1.1, 0.0],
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
                branch_root=robot_root, name="torso_lift_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="arm_right_tool_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoCamera(RobotCamera[FieldOfViewCameraModel]):
    """
    The camera in the Tiago's head, attached to its robot model's optical frame, which
    iai_tiago_description gives 640 by 480 square pixels and 1.09956 radians across.
    """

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
                branch_root=robot_root, name="head_front_camera_optical_frame"
            ),
            camera_model=FieldOfViewCameraModel(
                angular_extent=FieldOfView(
                    horizontal_angle=1.09956, vertical_angle=0.86162
                ),
                image_resolution=CameraResolution(width=640, height=480),
            ),
            minimal_height=1.0665,
            maximal_height=1.4165,
            default_camera=True,
        )

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []


@dataclass(eq=False, kw_only=True)
class TiagoNeck(Neck[TiagoCamera]):
    """
    The neck of the Tiago, carrying its camera.
    """

    def setup_hardware_interfaces(self):
        controlled_joints = [
            TiagoJoint.HEAD_1,
            TiagoJoint.HEAD_2,
        ]
        for joint_name in controlled_joints:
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
                branch_root=robot_root, name="torso_lift_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="head_2_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoTorso(
    Torso, HasLeftRightArm[TiagoLeftArm, TiagoRightArm], HasNeck[TiagoNeck]
):
    """
    The torso of the Tiago, carrying its arms and its neck.
    """

    def setup_hardware_interfaces(self):
        controlled_joints = [
            TiagoJoint.TORSO_LIFT,
        ]
        for joint_name in controlled_joints:
            connection: ActiveConnection = self._world.get_connection_by_name(
                name=joint_name
            )
            self._world.set_dofs_has_hardware_interface(
                dofs=connection.active_dofs, value=True
            )

    def setup_joint_states(self) -> list[JointState]:
        torso_joint = self.active_connections
        torso_low = JointState.from_mapping(
            name=PrefixedName(name="torso_low", prefix=self.name.name),
            mapping=dict(zip(torso_joint, [0.0])),
            state_type=TorsoState.LOW,
        )

        torso_mid = JointState.from_mapping(
            name=PrefixedName(name="torso_mid", prefix=self.name.name),
            mapping=dict(zip(torso_joint, [0.175])),
            state_type=TorsoState.MID,
        )

        torso_high = JointState.from_mapping(
            name=PrefixedName(name="torso_high", prefix=self.name.name),
            mapping=dict(zip(torso_joint, [0.34])),
            state_type=TorsoState.HIGH,
        )

        return [torso_low, torso_mid, torso_high]

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="torso_fixed_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="torso_lift_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoBaseLidar(Lidar):
    """
    The SICK TIM551 scanner sweeping the floor in front of the Tiago's base.

    ..note:: The description's own beam count is not a whole number, so the scanner's
        angular resolution of a third of a degree gives the angle between two beams.
    """

    @classmethod
    def from_source(
        cls, *, robot_root: KinematicStructureEntity, source: LidarSource
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="base_laser_link"
            ),
            scan_pattern=ScanPattern(
                minimum_angle=-1.658133,
                maximum_angle=1.66347956,
                angle_increment=0.00581718,
                minimum_range=0.05,
                maximum_range=10.0,
            ),
            source=source,
        )


@dataclass(eq=False, kw_only=True)
class TiagoMobileBase(
    MobileBase[DifferentialDrive],
    HasTorso[TiagoTorso],
    HasLidar[TiagoBaseLidar],
):
    """Differential-drive mobile base of the Tiago robot carrying its torso"""

    @classproperty
    def topic_name(cls) -> str:
        """
        The topic the Tiago publishes its odometry on.
        """
        return TiagoOdomTopic.ODOMETRY

    @classproperty
    def forward_axis(cls) -> Vector3Dimensional:
        return Vector3Dimensional.X()

    full_body_controlled: bool = field(default=True, kw_only=True)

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
                branch_root=robot_root, name="base_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Tiago(AbstractRobot, HasMobileBase[TiagoMobileBase]):
    """
    The Tiago++ robot by PAL Robotics with updated Robotiq grippers.

    https://pal-robotics.com/blog/tiago-bi-manual-robot-research/
    """

    @classmethod
    def get_ros_file_path(cls) -> str:
        return "package://iai_tiago_description/urdf/tiago_from_our_robot.urdf"

    @classmethod
    def _get_root_body_name(cls) -> str:
        return "base_footprint"

    @classproperty
    def speech_recognition_topic(cls) -> str:
        """
        :return: The topic of the sentences the Tiago's ROS4HRI speech recognition
            recognized, spoken by any voice.
        """
        return TiagoSpeechRecognitionTopic.ANONYMOUS_SPEAKER

    @classproperty
    def text_to_speech_action_server(cls) -> str:
        """
        :return: The ROS4HRI say skill, through which the Tiago speaks.
        """
        return TiagoTextToSpeechActionServer.SAY_SKILL

    def _setup_collision_rules(self) -> None:
        srdf_path = os.path.join(
            Path(files("semantic_digital_twin")).parent.parent,
            "resources",
            "collision_configs",
            "tiago_from_our_robot.srdf",
        )
        self._world.collision_manager.add_ignore_collision_rule(
            rule=CollisionSRDF(srdf_file=Path(srdf_path)).load_self_collision_matrix(
                world=self._world
            )
        )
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
            ]
        )

    def _setup_velocity_limits(self):
        vel_limits = defaultdict(lambda: 1.0)
        self.tighten_dof_velocity_limits_of_1dof_connections(new_limits=vel_limits)


# %% names in MuJoCo's own model of the robot


class TiagoMujocoFingerJoint(JointName):
    """
    Names of the sliding finger joints of MuJoCo's own model of the Tiago, which has
    them in place of the URDF's linkage; its other joints are named as in
    :class:`TiagoJoint`.
    """

    LEFT_GRIPPER_LEFT_FINGER = "gripper_left_left_finger_joint"
    LEFT_GRIPPER_RIGHT_FINGER = "gripper_left_right_finger_joint"
    RIGHT_GRIPPER_LEFT_FINGER = "gripper_right_left_finger_joint"
    RIGHT_GRIPPER_RIGHT_FINGER = "gripper_right_right_finger_joint"


class TiagoMujocoBody(StrEnum):
    """
    Names of the bodies of MuJoCo's own model of the Tiago that its parts are rooted in
    or end at.
    """

    BASE = "base_link"
    TORSO_LIFT = "torso_lift_link"
    HEAD = "head_2_link"

    LEFT_WRIST = "arm_left_7_link"
    LEFT_GRIPPER_GRASPING_FRAME = "gripper_left_grasping_frame"
    LEFT_GRIPPER_LEFT_FINGER_PAD = "gripper_left_left_finger_pad"
    LEFT_GRIPPER_RIGHT_FINGER_PAD = "gripper_left_right_finger_pad"

    RIGHT_WRIST = "arm_right_7_link"
    RIGHT_GRIPPER_GRASPING_FRAME = "gripper_right_grasping_frame"
    RIGHT_GRIPPER_LEFT_FINGER_PAD = "gripper_right_left_finger_pad"
    RIGHT_GRIPPER_RIGHT_FINGER_PAD = "gripper_right_right_finger_pad"


# %% what MuJoCo's own model of the robot drives its joints with


@dataclass(eq=False, kw_only=True)
class ServoedByItsMujocoModel(ServoedRobotPart, ABC):
    """
    A part of the MuJoCo Tiago whose joints are driven in a physical simulation by the
    drives of :attr:`drive_of_each_model_joint`.
    """

    @classproperty
    def drive_of_each_model_joint(cls) -> dict[str, JointDrive]:
        """
        What drives every servoed joint of the MuJoCo description, by the name that
        description gives it: the stiffness and force limit of the position actuators
        of ``tiago_dual_position.xml``, and the damping MuJoCo works out for the damping
        ratio of 1 they state.
        """
        return {
            TiagoJoint.TORSO_LIFT: JointDrive(
                gains=ServoGains(stiffness=50000.0, damping=2361.08, torque_limit=500.0)
            ),
            TiagoJoint.HEAD_1: JointDrive(
                gains=ServoGains(stiffness=20.0, damping=0.83, torque_limit=5.197)
            ),
            TiagoJoint.HEAD_2: JointDrive(
                gains=ServoGains(stiffness=20.0, damping=0.87, torque_limit=5.197)
            ),
            TiagoJoint.LEFT_ARM_1: JointDrive(
                gains=ServoGains(stiffness=250.0, damping=48.53, torque_limit=43.0)
            ),
            TiagoJoint.LEFT_ARM_2: JointDrive(
                gains=ServoGains(stiffness=1500.0, damping=94.28, torque_limit=43.0)
            ),
            TiagoJoint.LEFT_ARM_3: JointDrive(
                gains=ServoGains(stiffness=600.0, damping=4.36, torque_limit=26.0)
            ),
            TiagoJoint.LEFT_ARM_4: JointDrive(
                gains=ServoGains(stiffness=1000.0, damping=35.38, torque_limit=26.0)
            ),
            TiagoJoint.LEFT_ARM_5: JointDrive(
                gains=ServoGains(stiffness=80.0, damping=0.97, torque_limit=3.0)
            ),
            TiagoJoint.LEFT_ARM_6: JointDrive(
                gains=ServoGains(stiffness=80.0, damping=2.57, torque_limit=6.6)
            ),
            TiagoJoint.LEFT_ARM_7: JointDrive(
                gains=ServoGains(stiffness=80.0, damping=0.54, torque_limit=6.6)
            ),
            TiagoJoint.RIGHT_ARM_1: JointDrive(
                gains=ServoGains(stiffness=250.0, damping=45.14, torque_limit=43.0)
            ),
            TiagoJoint.RIGHT_ARM_2: JointDrive(
                gains=ServoGains(stiffness=1500.0, damping=87.68, torque_limit=43.0)
            ),
            TiagoJoint.RIGHT_ARM_3: JointDrive(
                gains=ServoGains(stiffness=600.0, damping=3.90, torque_limit=26.0)
            ),
            TiagoJoint.RIGHT_ARM_4: JointDrive(
                gains=ServoGains(stiffness=1000.0, damping=33.51, torque_limit=26.0)
            ),
            TiagoJoint.RIGHT_ARM_5: JointDrive(
                gains=ServoGains(stiffness=80.0, damping=0.66, torque_limit=3.0)
            ),
            TiagoJoint.RIGHT_ARM_6: JointDrive(
                gains=ServoGains(stiffness=80.0, damping=2.56, torque_limit=6.6)
            ),
            TiagoJoint.RIGHT_ARM_7: JointDrive(
                gains=ServoGains(stiffness=80.0, damping=0.53, torque_limit=6.6)
            ),
            TiagoMujocoFingerJoint.LEFT_GRIPPER_LEFT_FINGER: JointDrive(
                gains=ServoGains(stiffness=500.0, damping=14.63, torque_limit=5.197)
            ),
            TiagoMujocoFingerJoint.LEFT_GRIPPER_RIGHT_FINGER: JointDrive(
                gains=ServoGains(stiffness=500.0, damping=14.63, torque_limit=5.197)
            ),
            TiagoMujocoFingerJoint.RIGHT_GRIPPER_LEFT_FINGER: JointDrive(
                gains=ServoGains(stiffness=500.0, damping=14.63, torque_limit=5.197)
            ),
            TiagoMujocoFingerJoint.RIGHT_GRIPPER_RIGHT_FINGER: JointDrive(
                gains=ServoGains(stiffness=500.0, damping=14.63, torque_limit=5.197)
            ),
        }

    @classproperty
    def holds_its_own_weight(cls) -> bool:
        return True

    @property
    def drive_of_each_joint(self) -> dict[str, JointDrive]:
        return {
            connection.name.name: self.drive_of_each_model_joint[connection.name.name]
            for connection in self.active_connections
            if isinstance(connection, ActiveConnection1DOF)
        }


@dataclass(eq=False, kw_only=True)
class TiagoMujocoLeftThumb(Finger):
    """
    The thumb of the TIAGo MuJoCo model's left gripper.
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
                branch_root=robot_root, name=TiagoMujocoBody.LEFT_WRIST
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root,
                name=TiagoMujocoBody.LEFT_GRIPPER_LEFT_FINGER_PAD,
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoMujocoLeftIndexFinger(Finger):
    """
    The index finger of the TIAGo MuJoCo model's left gripper.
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
                branch_root=robot_root, name=TiagoMujocoBody.LEFT_WRIST
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root,
                name=TiagoMujocoBody.LEFT_GRIPPER_RIGHT_FINGER_PAD,
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoMujocoRightThumb(Finger):
    """
    The thumb of the TIAGo MuJoCo model's right gripper.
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
                branch_root=robot_root, name=TiagoMujocoBody.RIGHT_WRIST
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root,
                name=TiagoMujocoBody.RIGHT_GRIPPER_LEFT_FINGER_PAD,
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoMujocoRightIndexFinger(Finger):
    """
    The index finger of the TIAGo MuJoCo model's right gripper.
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
                branch_root=robot_root, name=TiagoMujocoBody.RIGHT_WRIST
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root,
                name=TiagoMujocoBody.RIGHT_GRIPPER_RIGHT_FINGER_PAD,
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoMujocoLeftGripper(
    EndEffector,
    HasTwoFingers[TiagoMujocoLeftThumb, TiagoMujocoLeftIndexFinger],
    ServoedByItsMujocoModel,
):
    """
    The left gripper of the TIAGo MuJoCo model, actuated by the model itself.
    """

    def setup_hardware_interfaces(self):
        pass

    def setup_joint_states(self) -> list[JointState]:
        """
        The hand opens and closes to the ends of its fingers' travel.
        """
        gripper_joints = self.active_connections
        gripper_open = JointState.from_mapping(
            name=PrefixedName(name=f"{self.name.name}_open", prefix=self.name.name),
            mapping={
                connection: connection.raw_dof.limits.upper.position
                for connection in gripper_joints
            },
            state_type=GripperState.OPEN,
        )
        gripper_close = JointState.from_mapping(
            name=PrefixedName(name=f"{self.name.name}_close", prefix=self.name.name),
            mapping={
                connection: connection.raw_dof.limits.lower.position
                for connection in gripper_joints
            },
            state_type=GripperState.CLOSE,
        )
        return [gripper_close, gripper_open]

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
                branch_root=robot_root, name=TiagoMujocoBody.LEFT_WRIST
            ),
            tool_frame=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name=TiagoMujocoBody.LEFT_GRIPPER_GRASPING_FRAME
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoMujocoRightGripper(
    EndEffector,
    HasTwoFingers[TiagoMujocoRightThumb, TiagoMujocoRightIndexFinger],
    ServoedByItsMujocoModel,
):
    """
    The right gripper of the TIAGo MuJoCo model, actuated by the model itself.
    """

    def setup_hardware_interfaces(self):
        pass

    def setup_joint_states(self) -> list[JointState]:
        """
        The hand opens and closes to the ends of its fingers' travel.
        """
        gripper_joints = self.active_connections
        gripper_open = JointState.from_mapping(
            name=PrefixedName(name=f"{self.name.name}_open", prefix=self.name.name),
            mapping={
                connection: connection.raw_dof.limits.upper.position
                for connection in gripper_joints
            },
            state_type=GripperState.OPEN,
        )
        gripper_close = JointState.from_mapping(
            name=PrefixedName(name=f"{self.name.name}_close", prefix=self.name.name),
            mapping={
                connection: connection.raw_dof.limits.lower.position
                for connection in gripper_joints
            },
            state_type=GripperState.CLOSE,
        )
        return [gripper_close, gripper_open]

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
                branch_root=robot_root, name=TiagoMujocoBody.RIGHT_WRIST
            ),
            tool_frame=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root,
                name=TiagoMujocoBody.RIGHT_GRIPPER_GRASPING_FRAME,
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoMujocoLeftArm(Arm[TiagoMujocoLeftGripper], ServoedByItsMujocoModel):
    """
    The left arm of the TIAGo MuJoCo model, ending in its left gripper.
    """

    def setup_hardware_interfaces(self):
        pass

    def setup_joint_states(self) -> list[JointState]:
        arm_park = JointState.from_mapping(
            name=PrefixedName(name="left_arm_park", prefix=self.name.name),
            mapping=dict(
                zip(
                    self.active_connections,
                    [0.27, -1.07, 1.5, 1.96, -2.0, 1.2, 0.5],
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
                branch_root=robot_root, name=TiagoMujocoBody.TORSO_LIFT
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name=TiagoMujocoBody.LEFT_WRIST
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoMujocoRightArm(Arm[TiagoMujocoRightGripper], ServoedByItsMujocoModel):
    """
    The right arm of the TIAGo MuJoCo model, ending in its right gripper.
    """

    def setup_hardware_interfaces(self):
        pass

    def setup_joint_states(self) -> list[JointState]:
        arm_park = JointState.from_mapping(
            name=PrefixedName(name="right_arm_park", prefix=self.name.name),
            mapping=dict(
                zip(
                    self.active_connections,
                    [0.27, -1.07, 1.5, 1.96, -2.0, 1.2, 0.5],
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
                branch_root=robot_root, name=TiagoMujocoBody.TORSO_LIFT
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name=TiagoMujocoBody.RIGHT_WRIST
            ),
        )


# %% MuJoCo camera


@dataclass(eq=False, kw_only=True)
class TiagoMujocoCamera(RobotCamera[FieldOfViewCameraModel]):
    """
    Head-mounted camera with optical forward aligned to the head's positive X axis, with
    the image of :class:`TiagoCamera`.
    """

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        """
        Attach an optical frame to the head below the supplied robot root.

        :param robot_root: Root of the robot branch containing the head.
        :return: Camera configured for the head's mounting frame.
        """
        return cls(
            root=cls.create_optical_body(
                mounting_body=robot_root._world.get_body_in_branch_by_name(
                    branch_root=robot_root, name=TiagoMujocoBody.HEAD
                ),
                parent_T_optical=HomogeneousTransformationMatrix3Dimensional(
                    data=[[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]]
                ),
            ),
            camera_model=FieldOfViewCameraModel(
                angular_extent=FieldOfView(
                    horizontal_angle=1.09956, vertical_angle=0.86162
                ),
                image_resolution=CameraResolution(width=640, height=480),
            ),
            minimal_height=1.0665,
            maximal_height=1.4165,
            default_camera=True,
        )

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []


@dataclass(eq=False, kw_only=True)
class TiagoMujocoNeck(Neck[TiagoMujocoCamera], ServoedByItsMujocoModel):
    """
    The neck of the TIAGo MuJoCo model, carrying its camera.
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
                branch_root=robot_root, name=TiagoMujocoBody.TORSO_LIFT
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name=TiagoMujocoBody.HEAD
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoMujocoTorso(
    Torso,
    HasLeftRightArm[TiagoMujocoLeftArm, TiagoMujocoRightArm],
    HasNeck[TiagoMujocoNeck],
    ServoedByItsMujocoModel,
):
    """
    The torso of the TIAGo MuJoCo model, carrying its arms and its neck.
    """

    def setup_hardware_interfaces(self):
        pass

    def setup_joint_states(self) -> list[JointState]:
        torso_joint = self.active_connections
        torso_low = JointState.from_mapping(
            name=PrefixedName(name="torso_low", prefix=self.name.name),
            mapping=dict(zip(torso_joint, [0.0])),
            state_type=TorsoState.LOW,
        )
        torso_mid = JointState.from_mapping(
            name=PrefixedName(name="torso_mid", prefix=self.name.name),
            mapping=dict(zip(torso_joint, [0.15])),
            state_type=TorsoState.MID,
        )
        torso_high = JointState.from_mapping(
            name=PrefixedName(name="torso_high", prefix=self.name.name),
            mapping=dict(zip(torso_joint, [0.35])),
            state_type=TorsoState.HIGH,
        )
        return [torso_low, torso_mid, torso_high]

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name=TiagoMujocoBody.BASE
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name=TiagoMujocoBody.TORSO_LIFT
            ),
        )


@dataclass(eq=False, kw_only=True)
class TiagoMujocoMobileBase(MobileBase[DifferentialDrive], HasTorso[TiagoMujocoTorso]):
    """
    The differential drive base of the TIAGo MuJoCo model, with its torso.
    """

    @classproperty
    def forward_axis(cls) -> Vector3Dimensional:
        return Vector3Dimensional.X()

    def setup_hardware_interfaces(self):
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @property
    def drive_servos(self) -> DriveServos:
        """
        Servos tuned for the base, which carries the whole robot, to follow its
        commanded velocity; they are not taken from the real robot.
        """
        return DriveServos(
            translation_gains=VelocityServoGains(damping=20000.0, torque_limit=10000.0),
            rotation_gains=VelocityServoGains(damping=5000.0, torque_limit=5000.0),
        )

    def _setup_servos(self) -> None:
        """
        Declare the drive's servos, see :meth:`MobileBase._setup_servos`, and let a
        physical simulation carry the weight of every body standing on the base.
        """
        super()._setup_servos()
        self._compensate_gravity()

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name=TiagoMujocoBody.BASE
            ),
            full_body_controlled=False,
        )


@dataclass(eq=False, kw_only=True)
class TiagoMujoco(AbstractRobot, HasMobileBase[TiagoMujocoMobileBase]):
    """
    Class that describes the Take It And Go Robot (TIAGo).

    Described by MuJoCo's own model of the robot, whose gripper is two sliding fingers,
    rather than by the URDF, whose gripper is a linkage. The model carries fewer bodies
    than the URDF, the camera's optical frame among those it leaves out.
    """

    @classmethod
    def get_ros_file_path(cls) -> str:
        return "package://iai_tiago_description/mjcf/tiago_dual.xml"

    @classmethod
    def from_description(cls) -> Self:
        """
        :return: This robot, read from its MJCF without the world body MJCF puts above
            every robot's root.
        """
        world = MJCFParser(file_path=cls.get_ros_file_path()).create_world()
        with world.modify_world():
            world.remove_kinematic_structure_entity(
                kinematic_structure_entity=world.root
            )
        return cls.from_world(world=world)

    @classmethod
    def _get_root_body_name(cls) -> str:
        return TiagoMujocoBody.BASE

    def _setup_collision_rules(self):
        """
        Avoid collisions with everything but the robot itself, whose description states
        which of its own bodies may touch.
        """
        self._world.collision_manager.extend_default_rules(
            rules=[
                AvoidExternalCollisions(
                    buffer_zone_distance=0.05, violated_distance=0.0, robot=self
                ),
            ]
        )

    def _setup_velocity_limits(self):
        self.tighten_dof_velocity_limits_of_1dof_connections(
            new_limits=defaultdict(lambda: 1.0)
        )
