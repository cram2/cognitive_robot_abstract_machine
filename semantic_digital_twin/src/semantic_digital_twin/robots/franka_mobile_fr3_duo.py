"""
The Franka Mobile FR3 Duo: two Franka FR3 arms with Franka Hands on a lifting spine of
Franka's mobile base, as Franka's own description ``mobile_fr3_duo_v0_2`` describes it.
"""

from __future__ import annotations

# %% Imports
import math
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from importlib.resources import files
from pathlib import Path

from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.classproperty import classproperty
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    RotationMatrix,
    Vector3Dimensional,
)
from typing_extensions import Generic, Self

from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidExternalCollisions,
    AvoidSelfCollisions,
)
from semantic_digital_twin.adapters.srdf import CollisionSRDF
from semantic_digital_twin.datastructures.definitions import (
    GripperState,
    JointName,
    StaticJointState,
    TorsoState,
)
from semantic_digital_twin.datastructures.camera_model import (
    CameraRange,
    FieldOfViewCameraModel,
)
from semantic_digital_twin.datastructures.field_of_view import FieldOfView
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_part_mixins import (
    TGenericEndEffector,
    HasLeftRightArm,
    HasMobileBase,
    HasSensors,
    HasTorso,
    HasTwoFingers,
)
from semantic_digital_twin.robots.robot_parts import (
    AbstractRobot,
    Arm,
    EndEffector,
    Finger,
    GripsWithASetForce,
    MobileBase,
    RobotCamera,
    ServoedRobotPart,
    Torso,
)
from semantic_digital_twin.world_description.connection_properties import (
    DriveServos,
    DriveVelocityLimits,
    JointDrive,
    ServoGains,
    VelocityServoGains,
)
from semantic_digital_twin.world_description.connections import OmniDrive
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

# %% Names of the description


class FrankaMobileFR3DuoSide(StrEnum):
    """
    The two sides of the robot, as the description prefixes the names of each arm's
    joints and links.
    """

    LEFT = "left"
    RIGHT = "right"

    @property
    def arm_prefix(self) -> str:
        """
        The prefix of the names of the joints and links of the arm on this side: the
        description names each arm after its side and its model, FR3 v2.1.
        """
        return f"{self.value}_fr3v2_1_"

    def body_name(self, *, body: FrankaMobileFR3DuoArmBody) -> str:
        """
        :return: The name of the link `body` of the arm on this side, as the description
            spells it.
        """
        return f"{self.arm_prefix}{body.value}"


class FrankaMobileFR3DuoArmBody(StrEnum):
    """
    The links of one arm the annotation is anchored on, without the side's prefix.
    """

    BASE = "link0"
    """
    The arm's base, where it sits on the mount.
    """

    FLANGE = "link8"
    """
    The arm's flange, which carries the hand.
    """

    HAND = "hand"
    """
    The Franka Hand's housing.
    """

    HAND_TCP = "hand_tcp"
    """
    The point between the Franka Hand's fingertips.
    """

    LEFT_FINGER = "leftfinger"
    """
    The Franka Hand's finger moved by its first finger joint.
    """

    RIGHT_FINGER = "rightfinger"
    """
    The Franka Hand's finger moved by its second finger joint.
    """


class FrankaMobileFR3DuoBody(StrEnum):
    """
    Links of the base and the spine the annotation is anchored on, as spelled in the
    description.
    """

    BASE = "base_link"
    """
    The mobile base's chassis, the root of the description.
    """

    SPINE = "franka_spine"
    """
    The column the spine lifts the arms along.
    """

    SPINE_CARRIAGE = "franka_spine_mounting_point"
    """
    The carriage the spine lifts, which carries the mount of both arms.
    """

    HEAD_CAMERA_MOUNT = "head_camera_mounting_point"
    """
    The frame on the fixed head a camera is mounted at, pitched down towards the front.
    """


class FrankaMobileFR3DuoJoint(JointName):
    """
    Names of the robot's commandable connections, as spelled in its description.

    Members are usable wherever a connection name is expected.
    """

    LEFT_ARM_1 = "left_fr3v2_1_joint1"
    LEFT_ARM_2 = "left_fr3v2_1_joint2"
    LEFT_ARM_3 = "left_fr3v2_1_joint3"
    LEFT_ARM_4 = "left_fr3v2_1_joint4"
    LEFT_ARM_5 = "left_fr3v2_1_joint5"
    LEFT_ARM_6 = "left_fr3v2_1_joint6"
    LEFT_ARM_7 = "left_fr3v2_1_joint7"

    RIGHT_ARM_1 = "right_fr3v2_1_joint1"
    RIGHT_ARM_2 = "right_fr3v2_1_joint2"
    RIGHT_ARM_3 = "right_fr3v2_1_joint3"
    RIGHT_ARM_4 = "right_fr3v2_1_joint4"
    RIGHT_ARM_5 = "right_fr3v2_1_joint5"
    RIGHT_ARM_6 = "right_fr3v2_1_joint6"
    RIGHT_ARM_7 = "right_fr3v2_1_joint7"

    LEFT_FINGER_1 = "left_fr3v2_1_finger_joint1"
    LEFT_FINGER_2 = "left_fr3v2_1_finger_joint2"
    RIGHT_FINGER_1 = "right_fr3v2_1_finger_joint1"
    RIGHT_FINGER_2 = "right_fr3v2_1_finger_joint2"

    SPINE = "franka_spine_vertical_joint"

    @classmethod
    def arm_joints(cls, *, side: FrankaMobileFR3DuoSide) -> list[Self]:
        """
        :return: The seven joints of the arm on `side`, ordered from base to tip.
        """
        return [cls(f"{side.arm_prefix}joint{index}") for index in range(1, 8)]

    @classmethod
    def finger_joints(cls, *, side: FrankaMobileFR3DuoSide) -> list[Self]:
        """
        :return: The two finger joints of the Franka Hand on `side`; the second mimics
            the first.
        """
        return [cls(f"{side.arm_prefix}finger_joint{index}") for index in range(1, 3)]


class FrankaMobileFR3DuoPassiveJoint(StrEnum):
    """
    The base's joints that roll, steer or swing with the drive rather than being
    commanded: the two steered drive wheels, the two casters and the rocker arm carrying
    the rear wheels.
    """

    FRONT_DRIVE_STEERING = "tmrv0_2_joint_0"
    FRONT_DRIVE_WHEEL = "tmrv0_2_joint_1"
    REAR_DRIVE_STEERING = "tmrv0_2_joint_2"
    REAR_DRIVE_WHEEL = "tmrv0_2_joint_3"
    FRONT_CASTER_STEERING = "caster_front_left_steering_joint"
    FRONT_CASTER_WHEEL = "caster_front_left_joint"
    REAR_CASTER_STEERING = "caster_rear_right_steering_joint"
    REAR_CASTER_WHEEL = "caster_rear_right_joint"
    ROCKER_ARM = "rocker_arm_joint"


# %% Cameras


@dataclass(eq=False, kw_only=True)
class FrankaMobileFR3DuoHeadCamera(RobotCamera[FieldOfViewCameraModel]):
    """
    The left eye of the ZED Mini on the fixed head; it rises with the spine.

    The eye's pose on the mount and its optics come from Franka's Isaac Sim assets
    (``frankarobotics/franka_simulation`` v0.1.0, ``payloads/base.usda`` and
    ``sensors/franka_vision_and_manipulation_kit.json``).
    """

    @classproperty
    def mount_P_eye(cls) -> tuple[float, float, float]:
        """
        Where the left eye sits in the mounting frame, in metres: the camera's centre
        1.325 cm above the mount and the left eye half the 6.3 cm baseline to the left.
        """
        return 0.0, 0.0315, 0.01325

    @classproperty
    def focal_length(cls) -> float:
        """
        The focal length of the simulated eye, in pixels.
        """
        return 700.0

    @classproperty
    def image_width(cls) -> int:
        """
        The width of the simulated image, in pixels.
        """
        return 1280

    @classproperty
    def image_height(cls) -> int:
        """
        The height of the simulated image, in pixels.
        """
        return 720

    @classproperty
    def depth_range(cls) -> CameraRange:
        """
        The distances the simulated depth image measures, in metres.
        """
        return CameraRange(minimum_distance=0.1, maximum_distance=10.0)

    @classproperty
    def image_field_of_view(cls) -> FieldOfView:
        """
        The angles the image spans, from its size and the focal length.
        """
        return FieldOfView(
            horizontal_angle=2 * math.atan(cls.image_width / 2 / cls.focal_length),
            vertical_angle=2 * math.atan(cls.image_height / 2 / cls.focal_length),
        )

    def _setup_servos(self) -> None:
        """
        Let a physical simulation carry the weight of the camera's optical frame, as it
        carries every other body standing on the base, see
        :meth:`FrankaMobileFR3DuoMobileBase._setup_servos`.
        """
        self._compensate_gravity()

    def setup_hardware_interfaces(self) -> None:
        """
        No hardware interface: the camera is fixed to the head.
        """

    def setup_joint_states(self) -> list[JointState]:
        """
        No joint states: the camera is fixed to the head.
        """
        return []

    @called_positionally
    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, robot_root: KinematicStructureEntity
    ) -> Self:
        world = robot_root._world
        mount = world.get_body_in_branch_by_name(
            branch_root=robot_root, name=FrankaMobileFR3DuoBody.HEAD_CAMERA_MOUNT
        )
        spine = world.get_connection_by_name(name=FrankaMobileFR3DuoJoint.SPINE)
        root_T_mount = world.compute_forward_kinematics_np(root=robot_root, tip=mount)
        height_at_lowest_spine = (
            (root_T_mount @ [*cls.mount_P_eye, 1.0])[2]
            - spine.position
            + spine.dof.limits.lower.position
        )
        travel = spine.dof.limits.upper.position - spine.dof.limits.lower.position
        optical_frame = cls.create_optical_body(
            mounting_body=mount,
            parent_T_optical=HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
                point=Point3Dimensional(*cls.mount_P_eye),
                rotation_matrix=RotationMatrix.from_vectors(
                    x=-Vector3Dimensional.Y(),
                    y=-Vector3Dimensional.Z(),
                    z=Vector3Dimensional.X(),
                ),
            ),
        )
        return cls(
            root=optical_frame,
            camera_model=FieldOfViewCameraModel(angular_extent=cls.image_field_of_view),
            camera_range=cls.depth_range,
            minimal_height=height_at_lowest_spine,
            maximal_height=height_at_lowest_spine + travel,
            default_camera=True,
        )


# %% Robot parts


@dataclass(eq=False, kw_only=True)
class FrankaMobileFR3DuoFinger(Finger, ABC):
    """
    A finger of one of the robot's Franka Hands.
    """

    @classproperty
    @abstractmethod
    def side(cls) -> FrankaMobileFR3DuoSide:
        """
        The side of the arm whose hand the finger belongs to.
        """

    @classproperty
    @abstractmethod
    def finger_body(cls) -> FrankaMobileFR3DuoArmBody:
        """
        The link of the finger.
        """

    def setup_hardware_interfaces(self) -> None:
        """
        No separate hardware interface for the finger: the hand drives it.
        """

    def setup_joint_states(self) -> list[JointState]:
        """
        No separate joint states for the finger.
        """
        return []

    @called_positionally
    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, robot_root: KinematicStructureEntity
    ) -> Self:
        world = robot_root._world
        return cls(
            root=world.get_body_in_branch_by_name(
                branch_root=robot_root,
                name=cls.side.body_name(body=FrankaMobileFR3DuoArmBody.HAND),
            ),
            tip=world.get_body_in_branch_by_name(
                branch_root=robot_root, name=cls.side.body_name(body=cls.finger_body)
            ),
        )


@dataclass(eq=False, kw_only=True)
class FrankaMobileFR3DuoLeftHandLeftFinger(FrankaMobileFR3DuoFinger):
    """
    The left finger of the left Franka Hand.
    """

    @classproperty
    def side(cls) -> FrankaMobileFR3DuoSide:
        return FrankaMobileFR3DuoSide.LEFT

    @classproperty
    def finger_body(cls) -> FrankaMobileFR3DuoArmBody:
        return FrankaMobileFR3DuoArmBody.LEFT_FINGER


@dataclass(eq=False, kw_only=True)
class FrankaMobileFR3DuoLeftHandRightFinger(FrankaMobileFR3DuoFinger):
    """
    The right finger of the left Franka Hand.
    """

    @classproperty
    def side(cls) -> FrankaMobileFR3DuoSide:
        return FrankaMobileFR3DuoSide.LEFT

    @classproperty
    def finger_body(cls) -> FrankaMobileFR3DuoArmBody:
        return FrankaMobileFR3DuoArmBody.RIGHT_FINGER


@dataclass(eq=False, kw_only=True)
class FrankaMobileFR3DuoRightHandLeftFinger(FrankaMobileFR3DuoFinger):
    """
    The left finger of the right Franka Hand.
    """

    @classproperty
    def side(cls) -> FrankaMobileFR3DuoSide:
        return FrankaMobileFR3DuoSide.RIGHT

    @classproperty
    def finger_body(cls) -> FrankaMobileFR3DuoArmBody:
        return FrankaMobileFR3DuoArmBody.LEFT_FINGER


@dataclass(eq=False, kw_only=True)
class FrankaMobileFR3DuoRightHandRightFinger(FrankaMobileFR3DuoFinger):
    """
    The right finger of the right Franka Hand.
    """

    @classproperty
    def side(cls) -> FrankaMobileFR3DuoSide:
        return FrankaMobileFR3DuoSide.RIGHT

    @classproperty
    def finger_body(cls) -> FrankaMobileFR3DuoArmBody:
        return FrankaMobileFR3DuoArmBody.RIGHT_FINGER


@dataclass(eq=False, kw_only=True)
class FrankaMobileFR3DuoGripper(EndEffector, GripsWithASetForce, ABC):
    """
    A Franka Hand, the parallel gripper on the flange of each arm, whose fingers each
    travel 4 cm.
    """

    @classproperty
    @abstractmethod
    def side(cls) -> FrankaMobileFR3DuoSide:
        """
        The side of the arm carrying the hand.
        """

    @classproperty
    def finger_travel(cls) -> float:
        """
        How far each finger moves from closed to open, in metres, as the description's
        finger joint limits state.
        """
        return 0.04

    @classproperty
    def squeeze(cls) -> float:
        """
        The whole finger travel, so the fingers are sent shut: the real hand grasps by
        closing until it touches what it holds and then pressing with a set force.
        """
        return cls.finger_travel

    @classproperty
    def default_finger_velocity(cls) -> float:
        """
        Slow enough not to knock what it grasps away, while a finger still crosses its
        whole travel in under a second.
        """
        return 0.05

    @classproperty
    def maximum_grasp_force(cls) -> float:
        """
        The hand's continuous grasping force, as Franka's datasheet states it.
        """
        return 70.0

    @classproperty
    def default_grasp_force(cls) -> float:
        """
        Enough to hold half a kilogram by friction as low as 0.3, with a margin of two.
        """
        return 20.0

    @property
    def drive_of_each_joint(self) -> dict[str, JointDrive]:
        """
        The first finger joint, and with it the second.

        Force limit: the :attr:`maximum_grasp_force` for each finger the servo pushes. Armature and joint
        damping: MuJoCo Menagerie's Franka Hand (``panda.xml``, ``bf75643``).
        """
        first_finger, _ = FrankaMobileFR3DuoJoint.finger_joints(side=self.side)
        return {
            first_finger: JointDrive(
                gains=ServoGains(
                    stiffness=40000.0,
                    damping=120.0,
                    torque_limit=2 * self.maximum_grasp_force,
                ),
                armature=0.1,
                joint_damping=1.0,
            )
        }

    def setup_hardware_interfaces(self) -> None:
        """
        Sets up hardware interfaces for the hand's finger joints.
        """
        for joint_name in FrankaMobileFR3DuoJoint.finger_joints(side=self.side):
            self._world.set_dofs_has_hardware_interface(
                dofs=self._world.get_connection_by_name(name=joint_name).active_dofs,
                value=True,
            )

    def setup_joint_states(self) -> list[JointState]:
        """
        Sets up the open and the closed state of the hand.
        """
        finger_joints = [
            self._world.get_connection_by_name(name=joint_name)
            for joint_name in FrankaMobileFR3DuoJoint.finger_joints(side=self.side)
        ]
        gripper_open = JointState.from_mapping(
            name=PrefixedName(name="gripper_open", prefix=self.name.name),
            mapping={joint: self.finger_travel for joint in finger_joints},
            state_type=GripperState.OPEN,
        )
        gripper_close = JointState.from_mapping(
            name=PrefixedName(name="gripper_close", prefix=self.name.name),
            mapping={joint: 0.0 for joint in finger_joints},
            state_type=GripperState.CLOSE,
        )
        return [gripper_open, gripper_close]

    @property
    def approach_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.Z(reference_frame=self.tool_frame)

    @property
    def closing_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.Y(reference_frame=self.tool_frame)

    @called_positionally
    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, robot_root: KinematicStructureEntity
    ) -> Self:
        world = robot_root._world
        return cls(
            root=world.get_body_in_branch_by_name(
                branch_root=robot_root,
                name=cls.side.body_name(body=FrankaMobileFR3DuoArmBody.FLANGE),
            ),
            tool_frame=world.get_body_in_branch_by_name(
                branch_root=robot_root,
                name=cls.side.body_name(body=FrankaMobileFR3DuoArmBody.HAND_TCP),
            ),
        )


@dataclass(eq=False, kw_only=True)
class FrankaMobileFR3DuoLeftGripper(
    FrankaMobileFR3DuoGripper,
    HasTwoFingers[
        FrankaMobileFR3DuoLeftHandLeftFinger, FrankaMobileFR3DuoLeftHandRightFinger
    ],
):
    """
    The Franka Hand of the left arm.
    """

    @classproperty
    def side(cls) -> FrankaMobileFR3DuoSide:
        return FrankaMobileFR3DuoSide.LEFT


@dataclass(eq=False, kw_only=True)
class FrankaMobileFR3DuoRightGripper(
    FrankaMobileFR3DuoGripper,
    HasTwoFingers[
        FrankaMobileFR3DuoRightHandLeftFinger, FrankaMobileFR3DuoRightHandRightFinger
    ],
):
    """
    The Franka Hand of the right arm.
    """

    @classproperty
    def side(cls) -> FrankaMobileFR3DuoSide:
        return FrankaMobileFR3DuoSide.RIGHT


@dataclass(eq=False, kw_only=True)
class FrankaMobileFR3DuoArm(
    Arm[TGenericEndEffector], ServoedRobotPart, Generic[TGenericEndEffector], ABC
):
    """
    A Franka FR3 arm of the robot, from its base on the mount to its flange.
    """

    @classproperty
    @abstractmethod
    def side(cls) -> FrankaMobileFR3DuoSide:
        """
        The side the arm is mounted on.
        """

    @classproperty
    @abstractmethod
    def park_posture(cls) -> dict[FrankaMobileFR3DuoJoint, float]:
        """
        The arm folded up and back over the base, its hand above the base's footprint
        and clear of the spine, the head and the other arm.
        """

    @classproperty
    def drives_from_base_to_tip(cls) -> list[JointDrive]:
        """
        The position servos of the seven joints as MuJoCo Menagerie drives the FR3 v2
        (``franka_fr3_v2/fr3v2.xml``, Apache-2.0, commit ``bf75643``): its gains, the
        damping of every joint and the armature of its default class; the force limits
        are Franka's effort limits, 87 Nm on joints 1 to 4 and 12 Nm on joints 5 to 7.
        """
        return [
            JointDrive(
                gains=ServoGains(
                    stiffness=stiffness, damping=stiffness / 10, torque_limit=effort
                ),
                armature=0.195,
                joint_damping=0.003,
            )
            for stiffness, effort in (
                (4500.0, 87.0),
                (4500.0, 87.0),
                (3500.0, 87.0),
                (3500.0, 87.0),
                (2000.0, 12.0),
                (2000.0, 12.0),
                (2000.0, 12.0),
            )
        ]

    @property
    def drive_of_each_joint(self) -> dict[str, JointDrive]:
        return dict(
            zip(
                FrankaMobileFR3DuoJoint.arm_joints(side=self.side),
                self.drives_from_base_to_tip,
            )
        )

    def setup_hardware_interfaces(self) -> None:
        """
        Sets up hardware interfaces for the arm joints.
        """
        for joint_name in FrankaMobileFR3DuoJoint.arm_joints(side=self.side):
            self._world.set_dofs_has_hardware_interface(
                dofs=self._world.get_connection_by_name(name=joint_name).active_dofs,
                value=True,
            )

    def setup_joint_states(self) -> list[JointState]:
        """
        Sets up the park posture of the arm.
        """
        mapping = {
            self._world.get_connection_by_name(name=joint_name): position
            for joint_name, position in self.park_posture.items()
        }
        return [
            JointState.from_mapping(
                name=PrefixedName(name="park", prefix=self.name.name),
                mapping=mapping,
                state_type=StaticJointState.PARK,
            )
        ]

    @called_positionally
    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, robot_root: KinematicStructureEntity
    ) -> Self:
        world = robot_root._world
        return cls(
            root=world.get_body_in_branch_by_name(
                branch_root=robot_root,
                name=cls.side.body_name(body=FrankaMobileFR3DuoArmBody.BASE),
            ),
            tip=world.get_body_in_branch_by_name(
                branch_root=robot_root,
                name=cls.side.body_name(body=FrankaMobileFR3DuoArmBody.FLANGE),
            ),
        )


@dataclass(eq=False, kw_only=True)
class FrankaMobileFR3DuoLeftArm(FrankaMobileFR3DuoArm[FrankaMobileFR3DuoLeftGripper]):
    """
    The left Franka FR3 arm.
    """

    @classproperty
    def side(cls) -> FrankaMobileFR3DuoSide:
        return FrankaMobileFR3DuoSide.LEFT

    @classproperty
    def park_posture(cls) -> dict[FrankaMobileFR3DuoJoint, float]:
        return {
            FrankaMobileFR3DuoJoint.LEFT_ARM_1: 0.0,
            FrankaMobileFR3DuoJoint.LEFT_ARM_2: -1.7,
            FrankaMobileFR3DuoJoint.LEFT_ARM_3: -1.2,
            FrankaMobileFR3DuoJoint.LEFT_ARM_4: -1.6,
            FrankaMobileFR3DuoJoint.LEFT_ARM_5: 0.0,
            FrankaMobileFR3DuoJoint.LEFT_ARM_6: 2.0,
            FrankaMobileFR3DuoJoint.LEFT_ARM_7: 0.785,
        }


@dataclass(eq=False, kw_only=True)
class FrankaMobileFR3DuoRightArm(FrankaMobileFR3DuoArm[FrankaMobileFR3DuoRightGripper]):
    """
    The right Franka FR3 arm.
    """

    @classproperty
    def side(cls) -> FrankaMobileFR3DuoSide:
        return FrankaMobileFR3DuoSide.RIGHT

    @classproperty
    def park_posture(cls) -> dict[FrankaMobileFR3DuoJoint, float]:
        return {
            FrankaMobileFR3DuoJoint.RIGHT_ARM_1: 0.0,
            FrankaMobileFR3DuoJoint.RIGHT_ARM_2: -1.7,
            FrankaMobileFR3DuoJoint.RIGHT_ARM_3: 1.2,
            FrankaMobileFR3DuoJoint.RIGHT_ARM_4: -1.6,
            FrankaMobileFR3DuoJoint.RIGHT_ARM_5: 0.0,
            FrankaMobileFR3DuoJoint.RIGHT_ARM_6: 2.0,
            FrankaMobileFR3DuoJoint.RIGHT_ARM_7: 0.785,
        }


@dataclass(eq=False, kw_only=True)
class FrankaMobileFR3DuoTorso(
    Torso,
    HasLeftRightArm[FrankaMobileFR3DuoLeftArm, FrankaMobileFR3DuoRightArm],
    ServoedRobotPart,
):
    """
    Franka's spine: a column lifting the mount of both arms by up to 0.85 m.
    """

    @property
    def drive_of_each_joint(self) -> dict[str, JointDrive]:
        """
        The spine's lifting joint.

        Franka publishes no gains for it; its stiffness, damping and armature are those of CRAM's PR2 torso lift, another column lifting
        both arms, its force limited to the spine's effort limit of 100 N in Franka's
        description. The base carries the weight above it, see
        :meth:`FrankaMobileFR3DuoMobileBase._setup_servos`.
        """
        return {
            FrankaMobileFR3DuoJoint.SPINE: JointDrive(
                gains=ServoGains(
                    stiffness=100000.0, damping=8000.0, torque_limit=100.0
                ),
                armature=1.0,
            )
        }

    def setup_hardware_interfaces(self) -> None:
        """
        Sets up the hardware interface for the spine's lifting joint.
        """
        self._world.set_dofs_has_hardware_interface(
            dofs=self._world.get_connection_by_name(
                name=FrankaMobileFR3DuoJoint.SPINE
            ).active_dofs,
            value=True,
        )

    @classproperty
    def working_height(cls) -> float:
        """
        How far, in metres, the parked spine stands raised: enough for the head camera,
        pitched 41 degrees down, to see a table top 0.65 to 0.85 m high from its front
        edge to beyond its middle, which it cannot from the lowest position.
        """
        return 0.3

    def setup_joint_states(self) -> list[JointState]:
        """
        Sets up the spine fully lowered, halfway up and fully raised, from the travel
        the description states, and parked at its :attr:`working_height`.
        """
        spine = self._world.get_connection_by_name(name=FrankaMobileFR3DuoJoint.SPINE)
        lowest = spine.dof.limits.lower.position
        highest = spine.dof.limits.upper.position
        torso_states = (
            ("torso_low", lowest, TorsoState.LOW),
            ("torso_mid", (lowest + highest) / 2, TorsoState.MID),
            ("torso_high", highest, TorsoState.HIGH),
            ("torso_park", self.working_height, StaticJointState.PARK),
        )
        return [
            JointState.from_mapping(
                name=PrefixedName(name=name, prefix=self.name.name),
                mapping={spine: height},
                state_type=state_type,
            )
            for name, height, state_type in torso_states
        ]

    @called_positionally
    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, robot_root: KinematicStructureEntity
    ) -> Self:
        world = robot_root._world
        return cls(
            root=world.get_body_in_branch_by_name(
                branch_root=robot_root, name=FrankaMobileFR3DuoBody.SPINE
            ),
            tip=world.get_body_in_branch_by_name(
                branch_root=robot_root, name=FrankaMobileFR3DuoBody.SPINE_CARRIAGE
            ),
        )


@dataclass(eq=False, kw_only=True)
class FrankaMobileFR3DuoMobileBase(
    MobileBase[OmniDrive], HasTorso[FrankaMobileFR3DuoTorso]
):
    """
    Franka's mobile base (TMR v0.2): two steered drive wheels and two casters, which
    move it in any direction on the floor.
    """

    @classproperty
    def forward_axis(cls) -> Vector3Dimensional:
        return Vector3Dimensional.X()

    @classproperty
    def drive_velocity_limits(cls) -> DriveVelocityLimits:
        """
        The base keeps to 0.1 m/s and 0.1 rad/s, as GARMI, built on Franka's mobile
        platform, does, instead of the limits of
        :meth:`MobileBase.drive_velocity_limits`.
        """
        return DriveVelocityLimits(translation=0.1, rotation=0.1)

    @property
    def drive_servos(self) -> DriveServos:
        """
        Servos moving the base, and with it the arms, at its commanded velocity in a
        physical simulation.

        Franka publishes none; these are CRAM's servos of the PR2's and the TIAGo's
        wheeled bases.
        """
        return DriveServos(
            translation_gains=VelocityServoGains(damping=20000.0, torque_limit=10000.0),
            rotation_gains=VelocityServoGains(damping=5000.0, torque_limit=5000.0),
        )

    def _setup_servos(self) -> None:
        """
        Declare the drive's servos, see :meth:`MobileBase._setup_servos`, and let a
        physical simulation carry the weight of every body standing on the base, as the
        real robot's controllers compensate gravity.
        """
        super()._setup_servos()
        self._compensate_gravity()

    def setup_hardware_interfaces(self) -> None:
        """
        No hardware interface for the wheels: the drive moves the base as a whole.
        """

    def setup_joint_states(self) -> list[JointState]:
        """
        No joint states for the mobile base.
        """
        return []

    @called_positionally
    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name=FrankaMobileFR3DuoBody.BASE
            ),
        )


@dataclass(eq=False, kw_only=True)
class FrankaMobileFR3Duo(
    AbstractRobot,
    HasSensors[FrankaMobileFR3DuoHeadCamera],
    HasMobileBase[FrankaMobileFR3DuoMobileBase],
):
    """
    Franka's Mobile FR3 Duo: an omnidirectional base, a lifting spine and two FR3 arms
    with Franka Hands.

    The ZED Mini on its fixed head is its camera.
    """

    @classproperty
    def highest_joint_velocity(cls) -> float:
        """
        The fastest, in rad/s or m/s, any joint of the robot moves, as GARMI's
        annotation keeps its FR3 arms; a joint the description limits further keeps its
        own limit.
        """
        return 0.2

    @classproperty
    def gripper_buffer_zone_distance(cls) -> float:
        """
        How far, in metres, the Franka Hands keep from everything outside the robot:

        closer than the rest of the robot, as Tracy's grippers, so that the fingertips
        reach down a 5 cm cube on a table.
        """
        return 0.015

    @classmethod
    def get_ros_file_path(cls) -> str:
        return "package://franka_description/robots/mobile_fr3_duo_v0_2/mobile_fr3_duo_v0_2.urdf.xacro"

    @classmethod
    def _get_root_body_name(cls) -> str:
        return FrankaMobileFR3DuoBody.BASE

    def _setup_velocity_limits(self) -> None:
        """
        Slows every joint down to :attr:`highest_joint_velocity`, keeping the
        description's own limit where it is lower.
        """
        self.tighten_dof_velocity_limits_of_1dof_connections(
            new_limits={
                connection: min(
                    connection.raw_dof.limits.upper.velocity,
                    self.highest_joint_velocity,
                )
                for connection in self._one_dof_connections
            }
        )

    def _setup_collision_rules(self) -> None:
        """
        Ignores the pairs of links of the robot's collision matrix, which never or
        always touch, and keeps the robot 5 cm from everything else and 3 cm from
        itself, as GARMI's annotation does; the hands keep
        :attr:`gripper_buffer_zone_distance` from everything else.
        """
        srdf_path = os.path.join(
            Path(files("semantic_digital_twin")).parent.parent,
            "resources",
            "collision_configs",
            "franka_mobile_fr3_duo.srdf",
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
        self._world.collision_manager.add_default_rule(
            rule=AvoidSelfCollisions(
                buffer_zone_distance=0.03, violated_distance=0.0, robot=self
            )
        )
        self._world.collision_manager.add_default_rule(
            rule=AvoidExternalCollisions(
                buffer_zone_distance=self.gripper_buffer_zone_distance,
                violated_distance=0.0,
                robot=self,
                body_subset={
                    body
                    for arm in self.all_arms
                    for body in arm.end_effector.bodies_with_collision
                },
            )
        )
