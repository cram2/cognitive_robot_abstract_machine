"""
UBTECH's Walker S2 humanoid with its dexterous hands: its joints, hands, arms, torso,
base and cameras, as UBTECH publishes its description in ``WalkerS2-Model``.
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

import numpy as np
from typing_extensions import Generic, Self

from krrood.patterns.classproperty import classproperty
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    RotationMatrix,
    Vector3Dimensional,
)
from semantic_digital_twin.adapters.srdf import CollisionSRDF
from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidExternalCollisions,
    AvoidSelfCollisions,
)
from semantic_digital_twin.datastructures.camera_model import FieldOfViewCameraModel
from semantic_digital_twin.datastructures.definitions import (
    GripperState,
    JointName,
    StaticJointState,
)
from semantic_digital_twin.datastructures.field_of_view import FieldOfView
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_part_mixins import (
    HasFingers,
    HasLeftRightArm,
    HasMobileBase,
    HasSensors,
    HasTorso,
    TGenericEndEffector,
)
from semantic_digital_twin.robots.robot_parts import (
    AbstractRobot,
    Arm,
    EndEffector,
    Finger,
    MobileBase,
    RobotCamera,
    Torso,
)
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
    OmniDrive,
)
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)

# %% Names in the description


class WalkerS2Joint(JointName):
    """
    Names of the Walker S2's commandable connections, as spelled in its URDF.

    Members are usable wherever a connection name is expected, so a configuration keyed
    by them stays a plain mapping of names to positions.
    """

    LEFT_HIP_ROLL = "L_hip_roll_joint"
    LEFT_HIP_YAW = "L_hip_yaw_joint"
    LEFT_HIP_PITCH = "L_hip_pitch_joint"
    LEFT_KNEE_PITCH = "L_knee_pitch_joint"
    LEFT_ANKLE_PITCH = "L_ankle_pitch_joint"
    LEFT_ANKLE_ROLL = "L_ankle_roll_joint"

    RIGHT_HIP_ROLL = "R_hip_roll_joint"
    RIGHT_HIP_YAW = "R_hip_yaw_joint"
    RIGHT_HIP_PITCH = "R_hip_pitch_joint"
    RIGHT_KNEE_PITCH = "R_knee_pitch_joint"
    RIGHT_ANKLE_PITCH = "R_ankle_pitch_joint"
    RIGHT_ANKLE_ROLL = "R_ankle_roll_joint"

    WAIST_YAW = "waist_yaw_joint"
    WAIST_PITCH = "waist_pitch_joint"

    LEFT_SHOULDER_PITCH = "L_shoulder_pitch_joint"
    LEFT_SHOULDER_ROLL = "L_shoulder_roll_joint"
    LEFT_SHOULDER_YAW = "L_shoulder_yaw_joint"
    LEFT_ELBOW_ROLL = "L_elbow_roll_joint"
    LEFT_ELBOW_YAW = "L_elbow_yaw_joint"
    LEFT_WRIST_PITCH = "L_wrist_pitch_joint"
    LEFT_WRIST_ROLL = "L_wrist_roll_joint"
    LEFT_THUMB_CMP = "L_thumb_cmp_joint"
    LEFT_THUMB_MPP = "L_thumb_mpp_joint"
    LEFT_THUMB_IP = "L_thumb_ip_joint"
    LEFT_INDEX_MPP = "L_index_mpp_joint"
    LEFT_INDEX_IP = "L_index_ip_joint"
    LEFT_MIDDLE_MPP = "L_middle_mpp_joint"
    LEFT_MIDDLE_IP = "L_middle_ip_joint"
    LEFT_RING_MPP = "L_ring_mpp_joint"
    LEFT_RING_IP = "L_ring_ip_joint"
    LEFT_LITTLE_MPP = "L_little_mpp_joint"
    LEFT_LITTLE_IP = "L_little_ip_joint"

    RIGHT_SHOULDER_PITCH = "R_shoulder_pitch_joint"
    RIGHT_SHOULDER_ROLL = "R_shoulder_roll_joint"
    RIGHT_SHOULDER_YAW = "R_shoulder_yaw_joint"
    RIGHT_ELBOW_ROLL = "R_elbow_roll_joint"
    RIGHT_ELBOW_YAW = "R_elbow_yaw_joint"
    RIGHT_WRIST_PITCH = "R_wrist_pitch_joint"
    RIGHT_WRIST_ROLL = "R_wrist_roll_joint"
    RIGHT_THUMB_CMP = "R_thumb_cmp_joint"
    RIGHT_THUMB_MPP = "R_thumb_mpp_joint"
    RIGHT_THUMB_IP = "R_thumb_ip_joint"
    RIGHT_INDEX_MPP = "R_index_mpp_joint"
    RIGHT_INDEX_IP = "R_index_ip_joint"
    RIGHT_MIDDLE_MPP = "R_middle_mpp_joint"
    RIGHT_MIDDLE_IP = "R_middle_ip_joint"
    RIGHT_RING_MPP = "R_ring_mpp_joint"
    RIGHT_RING_IP = "R_ring_ip_joint"
    RIGHT_LITTLE_MPP = "R_little_mpp_joint"
    RIGHT_LITTLE_IP = "R_little_ip_joint"


class WalkerS2Body(StrEnum):
    """
    The links the annotation is anchored on that belong to neither side.
    """

    BASE = "base_link"
    """
    The pelvis, which the legs and the waist hang from.
    """

    WAIST = "waist_pitch_link"
    """
    The upper body beyond the waist's two joints, which carries the arms.
    """

    HEAD = "head_pitch_link"
    """
    The head, fixed on the upper body, which carries four of the cameras.
    """


class WalkerS2Side(StrEnum):
    """
    The two sides of the robot, as the description prefixes the names of their joints
    and links.
    """

    LEFT = "L"
    RIGHT = "R"

    @property
    def gripper_frame_name(self) -> str:
        """
        The name REP 120 gives the gripper frame of the hand on this side.
        """
        return f"{self.value.lower()}_gripper"

    def body_name(self, *, body: str) -> str:
        """
        :param body: The name of a link of one side, without the side's prefix.
        :return: The name of that link on this side, as the description spells it.
        """
        return f"{self.value}_{body}"


class WalkerS2Digit(StrEnum):
    """
    The five digits of a hand, as the description names their joints and links.
    """

    THUMB = "thumb"
    INDEX = "index"
    MIDDLE = "middle"
    RING = "ring"
    LITTLE = "little"


# %% Fingers


class WalkerS2Finger(Finger, ABC):
    """
    A digit of one of the Walker S2's hands, from the palm to the link of its last
    joint.
    """

    @classproperty
    @abstractmethod
    def side(cls) -> WalkerS2Side:
        """
        The side of the hand the digit belongs to.
        """

    @classproperty
    @abstractmethod
    def digit(cls) -> WalkerS2Digit:
        """
        Which digit of the hand it is.
        """

    def setup_hardware_interfaces(self) -> None:
        """
        No separate hardware interface for the digit: its hand drives it.
        """

    def setup_joint_states(self) -> list[JointState]:
        """
        No separate joint states for the digit: its hand opens and closes it.
        """
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        world = robot_root._world
        return cls(
            root=world.get_body_in_branch_by_name(
                branch_root=robot_root, name=cls.side.body_name(body="palm_link")
            ),
            tip=world.get_body_in_branch_by_name(
                branch_root=robot_root,
                name=cls.side.body_name(body=f"{cls.digit.value}_ip_link"),
            ),
        )


@dataclass(eq=False, kw_only=True)
class WalkerS2LeftThumb(WalkerS2Finger):
    """
    The thumb of the left hand.
    """

    @classproperty
    def side(cls) -> WalkerS2Side:
        return WalkerS2Side.LEFT

    @classproperty
    def digit(cls) -> WalkerS2Digit:
        return WalkerS2Digit.THUMB


@dataclass(eq=False, kw_only=True)
class WalkerS2LeftIndexFinger(WalkerS2Finger):
    """
    The index finger of the left hand.
    """

    @classproperty
    def side(cls) -> WalkerS2Side:
        return WalkerS2Side.LEFT

    @classproperty
    def digit(cls) -> WalkerS2Digit:
        return WalkerS2Digit.INDEX


@dataclass(eq=False, kw_only=True)
class WalkerS2LeftMiddleFinger(WalkerS2Finger):
    """
    The middle finger of the left hand.
    """

    @classproperty
    def side(cls) -> WalkerS2Side:
        return WalkerS2Side.LEFT

    @classproperty
    def digit(cls) -> WalkerS2Digit:
        return WalkerS2Digit.MIDDLE


@dataclass(eq=False, kw_only=True)
class WalkerS2LeftRingFinger(WalkerS2Finger):
    """
    The ring finger of the left hand.
    """

    @classproperty
    def side(cls) -> WalkerS2Side:
        return WalkerS2Side.LEFT

    @classproperty
    def digit(cls) -> WalkerS2Digit:
        return WalkerS2Digit.RING


@dataclass(eq=False, kw_only=True)
class WalkerS2LeftLittleFinger(WalkerS2Finger):
    """
    The little finger of the left hand.
    """

    @classproperty
    def side(cls) -> WalkerS2Side:
        return WalkerS2Side.LEFT

    @classproperty
    def digit(cls) -> WalkerS2Digit:
        return WalkerS2Digit.LITTLE


@dataclass(eq=False, kw_only=True)
class WalkerS2RightThumb(WalkerS2Finger):
    """
    The thumb of the right hand.
    """

    @classproperty
    def side(cls) -> WalkerS2Side:
        return WalkerS2Side.RIGHT

    @classproperty
    def digit(cls) -> WalkerS2Digit:
        return WalkerS2Digit.THUMB


@dataclass(eq=False, kw_only=True)
class WalkerS2RightIndexFinger(WalkerS2Finger):
    """
    The index finger of the right hand.
    """

    @classproperty
    def side(cls) -> WalkerS2Side:
        return WalkerS2Side.RIGHT

    @classproperty
    def digit(cls) -> WalkerS2Digit:
        return WalkerS2Digit.INDEX


@dataclass(eq=False, kw_only=True)
class WalkerS2RightMiddleFinger(WalkerS2Finger):
    """
    The middle finger of the right hand.
    """

    @classproperty
    def side(cls) -> WalkerS2Side:
        return WalkerS2Side.RIGHT

    @classproperty
    def digit(cls) -> WalkerS2Digit:
        return WalkerS2Digit.MIDDLE


@dataclass(eq=False, kw_only=True)
class WalkerS2RightRingFinger(WalkerS2Finger):
    """
    The ring finger of the right hand.
    """

    @classproperty
    def side(cls) -> WalkerS2Side:
        return WalkerS2Side.RIGHT

    @classproperty
    def digit(cls) -> WalkerS2Digit:
        return WalkerS2Digit.RING


@dataclass(eq=False, kw_only=True)
class WalkerS2RightLittleFinger(WalkerS2Finger):
    """
    The little finger of the right hand.
    """

    @classproperty
    def side(cls) -> WalkerS2Side:
        return WalkerS2Side.RIGHT

    @classproperty
    def digit(cls) -> WalkerS2Digit:
        return WalkerS2Digit.LITTLE


# %% Hands


class WalkerS2Hand(EndEffector, ABC):
    """
    A five-fingered hand of the Walker S2.

    Its fingers curl towards the palm's -y side, and its thumb swings along the palm's x
    axis towards them.
    """

    @classproperty
    @abstractmethod
    def side(cls) -> WalkerS2Side:
        """
        The side of the arm the hand is on.
        """

    @classproperty
    def palm_T_tool_frame(cls) -> HomogeneousTransformationMatrix3Dimensional:
        """
        The tool frame in the palm's frame, REP 120's gripper frame, which the
        description lacks: where the thumb meets the index finger as the hand closes,
        4.5 cm in front of the palm and 12.5 cm out along the fingers, its x axis
        pointing out of the palm and its y axis along the thumb's closing.
        """
        return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            y=-0.045, z=0.125, yaw=-math.pi / 2
        )

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        """
        Opens the hand with every joint at zero, where the description stretches the
        fingers out, and closes it with every joint at the end of its range away from
        zero.
        """
        joints = self.active_connections
        hand_open = JointState.from_mapping(
            name=PrefixedName(name=f"{self.name.name}_open", prefix=self.name.name),
            mapping={joint: 0.0 for joint in joints},
            state_type=GripperState.OPEN,
        )
        hand_closed = JointState.from_mapping(
            name=PrefixedName(name=f"{self.name.name}_close", prefix=self.name.name),
            mapping={
                joint: max(
                    joint.dof.limits.lower.position,
                    joint.dof.limits.upper.position,
                    key=abs,
                )
                for joint in joints
            },
            state_type=GripperState.CLOSE,
        )
        return [hand_open, hand_closed]

    @property
    def approach_axis(self) -> Vector3Dimensional:
        """
        The tool frame's x axis, out of the palm: the hand travels palm first towards
        the object.
        """
        return Vector3Dimensional.X(reference_frame=self.tool_frame)

    @property
    def closing_axis(self) -> Vector3Dimensional:
        """
        The tool frame's y axis, along which the thumb closes towards the fingers.
        """
        return Vector3Dimensional.Y(reference_frame=self.tool_frame)

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        palm = robot_root._world.get_body_in_branch_by_name(
            branch_root=robot_root, name=cls.side.body_name(body="palm_link")
        )
        return cls(root=palm, tool_frame=cls._create_tool_frame(palm=palm))

    @classmethod
    def _create_tool_frame(cls, *, palm: Body) -> Body:
        """
        Called while :meth:`~AbstractRobot.from_world` modifies the world.

        :param palm: The palm of a hand on this side.
        :return: A new geometry-free body at :attr:`palm_T_tool_frame`, fixed to `palm`.
        """
        tool_frame = Body(
            name=PrefixedName(
                name=cls.side.gripper_frame_name,
                prefix=palm.name.prefix,
            )
        )
        palm._world.add_connection(
            connection=FixedConnection(
                parent=palm,
                child=tool_frame,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional(
                    data=cls.palm_T_tool_frame,
                    reference_frame=palm,
                    child_frame=tool_frame,
                ),
            )
        )
        return tool_frame


@dataclass(eq=False, kw_only=True)
class WalkerS2LeftHand(
    WalkerS2Hand,
    HasFingers[
        WalkerS2LeftThumb,
        WalkerS2LeftIndexFinger,
        WalkerS2LeftMiddleFinger,
        WalkerS2LeftRingFinger,
        WalkerS2LeftLittleFinger,
    ],
):
    """
    The left hand.
    """

    @classproperty
    def side(cls) -> WalkerS2Side:
        return WalkerS2Side.LEFT


@dataclass(eq=False, kw_only=True)
class WalkerS2RightHand(
    WalkerS2Hand,
    HasFingers[
        WalkerS2RightThumb,
        WalkerS2RightIndexFinger,
        WalkerS2RightMiddleFinger,
        WalkerS2RightRingFinger,
        WalkerS2RightLittleFinger,
    ],
):
    """
    The right hand.
    """

    @classproperty
    def side(cls) -> WalkerS2Side:
        return WalkerS2Side.RIGHT


# %% Arms, torso and base


class WalkerS2Arm(Arm[TGenericEndEffector], Generic[TGenericEndEffector], ABC):
    """
    An arm of the Walker S2, from the upper body it hangs from to its wrist.
    """

    @classproperty
    @abstractmethod
    def side(cls) -> WalkerS2Side:
        """
        The side the arm hangs on.
        """

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        """
        Parks the arm with every joint at zero, where the description lets it hang down
        beside the body.
        """
        return [
            JointState.from_mapping(
                name=PrefixedName(
                    name=f"{self.side.name.lower()}_arm_park", prefix=self.name.name
                ),
                mapping={joint: 0.0 for joint in self.active_connections},
                state_type=StaticJointState.PARK,
            )
        ]

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        world = robot_root._world
        return cls(
            root=world.get_body_in_branch_by_name(
                branch_root=robot_root, name=WalkerS2Body.WAIST
            ),
            tip=world.get_body_in_branch_by_name(
                branch_root=robot_root, name=cls.side.body_name(body="wrist_roll_link")
            ),
        )


@dataclass(eq=False, kw_only=True)
class WalkerS2LeftArm(WalkerS2Arm[WalkerS2LeftHand]):
    """
    The left arm, ending in the left hand.
    """

    @classproperty
    def side(cls) -> WalkerS2Side:
        return WalkerS2Side.LEFT


@dataclass(eq=False, kw_only=True)
class WalkerS2RightArm(WalkerS2Arm[WalkerS2RightHand]):
    """
    The right arm, ending in the right hand.
    """

    @classproperty
    def side(cls) -> WalkerS2Side:
        return WalkerS2Side.RIGHT


@dataclass(eq=False, kw_only=True)
class WalkerS2Torso(Torso, HasLeftRightArm[WalkerS2LeftArm, WalkerS2RightArm]):
    """
    The waist of the Walker S2, which turns and bends the upper body carrying its arms.
    """

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        world = robot_root._world
        return cls(
            root=world.get_body_in_branch_by_name(
                branch_root=robot_root, name=WalkerS2Body.BASE
            ),
            tip=world.get_body_in_branch_by_name(
                branch_root=robot_root, name=WalkerS2Body.WAIST
            ),
        )


@dataclass(eq=False, kw_only=True)
class WalkerS2MobileBase(MobileBase[OmniDrive]):
    """
    The legs of the Walker S2, moved as an omnidirectional drive of its pelvis; the leg
    joints themselves are never commanded.
    """

    @classproperty
    def forward_axis(cls) -> Vector3Dimensional:
        """
        The pelvis' x axis, along which the description points the feet.
        """
        return Vector3Dimensional.X()

    def setup_hardware_interfaces(self) -> None:
        """
        No hardware interface for the leg joints: the drive alone moves the base.
        """

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name=WalkerS2Body.BASE
            ),
        )


# %% Cameras


class WalkerS2Camera(RobotCamera[FieldOfViewCameraModel], ABC):
    """
    A camera of the Walker S2, which the URDF lacks, placed as UBTECH's USD stage of the
    robot in the same repository, ``Collected_WalkerS2/s2_v1.usd``, places it: within
    about a centimetre, the stage being a slightly different version of the robot.
    """

    @classproperty
    @abstractmethod
    def name_in_stage(cls) -> str:
        """
        The name the USD stage gives the camera's frame, which names the optical frame.
        """

    @classproperty
    @abstractmethod
    def mounting_body(cls) -> WalkerS2Body:
        """
        The link the camera is fixed to.
        """

    @classproperty
    @abstractmethod
    def mount_P_camera(cls) -> tuple[float, float, float]:
        """
        Where the camera sits in the frame of :attr:`mounting_body`, in metres.
        """

    @classproperty
    @abstractmethod
    def mount_viewing_direction(cls) -> tuple[float, float, float]:
        """
        The unit vector the camera looks along, in the frame of :attr:`mounting_body`.
        """

    @classproperty
    @abstractmethod
    def mount_right_direction(cls) -> tuple[float, float, float]:
        """
        The unit vector towards its image's right, in the frame of
        :attr:`mounting_body`.
        """

    @classproperty
    def is_default_camera(cls) -> bool:
        """
        Whether the robot sees through this camera by default.
        """
        return False

    @classproperty
    def image_field_of_view(cls) -> FieldOfView:
        """
        The angles the image spans, from the optics the stage gives all six cameras, an
        18.14756 mm focal length over a 20.955 by 15.2908 mm aperture.

        These are Isaac Sim's default camera, not UBTECH's: an assumption until the real
        ones are known.
        """
        return FieldOfView(
            horizontal_angle=2 * math.atan(20.955 / 2 / 18.14756),
            vertical_angle=2 * math.atan(15.2908 / 2 / 18.14756),
        )

    def setup_hardware_interfaces(self) -> None:
        """
        No hardware interface: the camera is fixed to its link.
        """

    def setup_joint_states(self) -> list[JointState]:
        """
        No joint states: the camera is fixed to its link.
        """
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        world = robot_root._world
        mount = world.get_body_in_branch_by_name(
            branch_root=robot_root, name=cls.mounting_body
        )
        minimal_height, maximal_height = cls.heights_above_the_soles(
            mount=mount, robot_root=robot_root
        )
        return cls(
            root=cls.create_optical_frame(mount=mount),
            camera_model=FieldOfViewCameraModel(angular_extent=cls.image_field_of_view),
            minimal_height=minimal_height,
            maximal_height=maximal_height,
            default_camera=cls.is_default_camera,
        )

    @classmethod
    def create_optical_frame(cls, *, mount: Body) -> Body:
        """
        :param mount: The robot's :attr:`mounting_body`.
        :return: A new geometry-free optical frame fixed to `mount`, looking along its z
            axis with its x axis to the image's right and its y axis down.
        """
        optical_frame = Body(
            name=PrefixedName(
                name=f"{cls.name_in_stage}_optical_frame", prefix=mount.name.prefix
            )
        )
        mount_T_optical = (
            HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
                point=Point3Dimensional(*cls.mount_P_camera),
                rotation_matrix=RotationMatrix.from_vectors(
                    x=Vector3Dimensional(*cls.mount_right_direction),
                    z=Vector3Dimensional(*cls.mount_viewing_direction),
                ),
            )
        )
        with mount._world.modify_world():
            mount._world.add_connection(
                connection=FixedConnection(
                    parent=mount,
                    child=optical_frame,
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional(
                        data=mount_T_optical,
                        reference_frame=mount,
                        child_frame=optical_frame,
                    ),
                )
            )
        return optical_frame

    @classmethod
    def heights_above_the_soles(
        cls, *, mount: Body, robot_root: KinematicStructureEntity
    ) -> tuple[float, float]:
        """
        :return: The lowest and the highest the camera gets above the robot's soles as
            the waist pitches through its range, the legs straight, in metres.
        """
        world = robot_root._world
        soles = min(
            body.collision.bounding_box_collection_in_frame(reference_frame=robot_root)
            .bounding_box()
            .min_z
            for body in world.get_kinematic_structure_entities_of_branch(
                root=robot_root
            )
            if isinstance(body, Body) and body.collision
        )
        root_T_mount = world.compute_forward_kinematics_np(root=robot_root, tip=mount)
        camera = (root_T_mount @ [*cls.mount_P_camera, 1.0])[:3]
        waist = world.get_connection_by_name(name=WalkerS2Joint.WAIST_PITCH)
        if mount not in world.get_kinematic_structure_entities_of_branch(
            root=waist.child
        ):
            return camera[2] - soles, camera[2] - soles
        root_T_waist = world.compute_forward_kinematics_np(
            root=robot_root, tip=waist.child
        )
        axis = (
            root_T_waist[:3, :3]
            @ (waist.screw_axis.rotation_per_unit_position.to_np()[:3])
        )
        lever = camera - root_T_waist[:3, 3]
        heights = [
            root_T_waist[2, 3]
            + cls.rotated_about(vector=lever, axis=axis, angle=angle)[2]
            - soles
            for angle in np.linspace(
                waist.dof.limits.lower.position - waist.position,
                waist.dof.limits.upper.position - waist.position,
                61,
            )
        ]
        return min(heights), max(camera[2] - soles, *heights)

    @staticmethod
    def rotated_about(
        *, vector: np.ndarray, axis: np.ndarray, angle: float
    ) -> np.ndarray:
        """
        :return: `vector` turned by `angle` radians about the unit vector `axis`, by
            Rodrigues' rotation formula.
        """
        return (
            vector * math.cos(angle)
            + np.cross(axis, vector) * math.sin(angle)
            + axis * (axis @ vector) * (1 - math.cos(angle))
        )


@dataclass(eq=False, kw_only=True)
class WalkerS2HeadStereoLeftCamera(WalkerS2Camera):
    """
    The left camera of the stereo pair in the face, looking ahead: the default camera.

    The stage puts it 1.2 cm further forward than the right one.
    """

    @classproperty
    def name_in_stage(cls) -> str:
        return "head_stereo_left"

    @classproperty
    def mounting_body(cls) -> WalkerS2Body:
        return WalkerS2Body.HEAD

    @classproperty
    def mount_P_camera(cls) -> tuple[float, float, float]:
        return 0.127, 0.032, 0.1325

    @classproperty
    def mount_viewing_direction(cls) -> tuple[float, float, float]:
        return 1.0, 0.0, 0.0

    @classproperty
    def mount_right_direction(cls) -> tuple[float, float, float]:
        return 0.0, -1.0, 0.0

    @classproperty
    def is_default_camera(cls) -> bool:
        """
        The robot sees through its left eye by default.
        """
        return True


@dataclass(eq=False, kw_only=True)
class WalkerS2HeadStereoRightCamera(WalkerS2Camera):
    """
    The right camera of the stereo pair in the face, 6.4 cm to the right of the left.
    """

    @classproperty
    def name_in_stage(cls) -> str:
        return "head_stereo_right"

    @classproperty
    def mounting_body(cls) -> WalkerS2Body:
        return WalkerS2Body.HEAD

    @classproperty
    def mount_P_camera(cls) -> tuple[float, float, float]:
        return 0.115, -0.032, 0.1325

    @classproperty
    def mount_viewing_direction(cls) -> tuple[float, float, float]:
        return 1.0, 0.0, 0.0

    @classproperty
    def mount_right_direction(cls) -> tuple[float, float, float]:
        return 0.0, -1.0, 0.0


@dataclass(eq=False, kw_only=True)
class WalkerS2HeadFisheyeLeftCamera(WalkerS2Camera):
    """
    The fisheye camera on the left side of the head, looking to the robot's left.
    """

    @classproperty
    def name_in_stage(cls) -> str:
        return "head_fisheye_left"

    @classproperty
    def mounting_body(cls) -> WalkerS2Body:
        return WalkerS2Body.HEAD

    @classproperty
    def mount_P_camera(cls) -> tuple[float, float, float]:
        return 0.027, 0.0797, 0.1046

    @classproperty
    def mount_viewing_direction(cls) -> tuple[float, float, float]:
        return 0.0, 1.0, 0.0

    @classproperty
    def mount_right_direction(cls) -> tuple[float, float, float]:
        return 1.0, 0.0, 0.0


@dataclass(eq=False, kw_only=True)
class WalkerS2HeadFisheyeRightCamera(WalkerS2Camera):
    """
    The fisheye camera on the right side of the head, looking to the robot's right.
    """

    @classproperty
    def name_in_stage(cls) -> str:
        return "head_fisheye_right"

    @classproperty
    def mounting_body(cls) -> WalkerS2Body:
        return WalkerS2Body.HEAD

    @classproperty
    def mount_P_camera(cls) -> tuple[float, float, float]:
        return 0.027, -0.0797, 0.1046

    @classproperty
    def mount_viewing_direction(cls) -> tuple[float, float, float]:
        return 0.0, -1.0, 0.0

    @classproperty
    def mount_right_direction(cls) -> tuple[float, float, float]:
        return -1.0, 0.0, 0.0


@dataclass(eq=False, kw_only=True)
class WalkerS2WaistFrontCamera(WalkerS2Camera):
    """
    The camera in the front of the pelvis, looking ahead and 0.7964 rad down.
    """

    @classproperty
    def name_in_stage(cls) -> str:
        return "waist_front_cam"

    @classproperty
    def mounting_body(cls) -> WalkerS2Body:
        return WalkerS2Body.BASE

    @classproperty
    def mount_P_camera(cls) -> tuple[float, float, float]:
        return 0.0768, 0.0, -0.0075

    @classproperty
    def mount_viewing_direction(cls) -> tuple[float, float, float]:
        return math.cos(0.7964), 0.0, -math.sin(0.7964)

    @classproperty
    def mount_right_direction(cls) -> tuple[float, float, float]:
        return 0.0, -1.0, 0.0


@dataclass(eq=False, kw_only=True)
class WalkerS2BackRearCamera(WalkerS2Camera):
    """
    The camera in the back of the upper body, looking behind the robot and 0.7966 rad
    down.
    """

    @classproperty
    def name_in_stage(cls) -> str:
        return "back_rear_cam"

    @classproperty
    def mounting_body(cls) -> WalkerS2Body:
        return WalkerS2Body.WAIST

    @classproperty
    def mount_P_camera(cls) -> tuple[float, float, float]:
        return -0.1544, 0.0, 0.3124

    @classproperty
    def mount_viewing_direction(cls) -> tuple[float, float, float]:
        return -math.cos(0.7966), 0.0, -math.sin(0.7966)

    @classproperty
    def mount_right_direction(cls) -> tuple[float, float, float]:
        return 0.0, 1.0, 0.0


# %% The robot


@dataclass(eq=False, kw_only=True)
class WalkerS2(
    AbstractRobot,
    HasMobileBase[WalkerS2MobileBase],
    HasTorso[WalkerS2Torso],
    HasSensors[
        WalkerS2HeadStereoLeftCamera,
        WalkerS2HeadStereoRightCamera,
        WalkerS2HeadFisheyeLeftCamera,
        WalkerS2HeadFisheyeRightCamera,
        WalkerS2WaistFrontCamera,
        WalkerS2BackRearCamera,
    ],
):
    """
    UBTECH's Walker S2, a humanoid with a turning and bending waist, two seven-joint
    arms, five-fingered hands and six cameras, read from the description UBTECH
    publishes.

    https://github.com/UBTECH-Robot/WalkerS2-Model
    """

    @classproperty
    def highest_joint_velocity(cls) -> float:
        """
        The fastest, in rad/s, any joint of the robot moves, as the Unitree G1's
        annotation keeps its joints: the description states no velocity limits.
        """
        return 1.0

    @classmethod
    def get_ros_file_path(cls) -> str:
        return "package://walker_s2_v1_world_description/walker_s2_urdf_with_hand3/walker_s2.urdf"

    @classmethod
    def _get_root_body_name(cls) -> str:
        return WalkerS2Body.BASE

    def _setup_velocity_limits(self) -> None:
        """
        Slows every joint down to :attr:`highest_joint_velocity`.
        """
        self.tighten_dof_velocity_limits_of_1dof_connections(
            new_limits={
                connection: self.highest_joint_velocity
                for connection in self._one_dof_connections
            }
        )

    def _setup_collision_rules(self) -> None:
        """
        Ignores the pairs of links of the robot's collision matrix, which never or
        always touch, and keeps the robot 5 cm from everything else and 3 cm from
        itself, as the Unitree G1's annotation does.
        """
        srdf_path = os.path.join(
            Path(files("semantic_digital_twin")).parent.parent,
            "resources",
            "collision_configs",
            "walker_s2.srdf",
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
                    buffer_zone_distance=0.03, violated_distance=0.0, robot=self
                ),
            ]
        )
