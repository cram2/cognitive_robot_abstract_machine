"""
The ARMAR-7 robot: its joints and robot parts.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass
from typing_extensions import Self

from krrood.patterns.classproperty import classproperty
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
from semantic_digital_twin.robots.robot_part_mixins import (
    HasLeftRightArm,
    HasNeck,
    HasTorso,
    HasMobileBase,
    HasFingers,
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
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.world_description.connections import OmniDrive
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

# %% Robot parts


class Armar7Joint(JointName):
    """
    Names of the Armar7's commandable connections, as spelled in its URDF.

    Members are usable wherever a connection name is expected, so a configuration keyed by
    them stays a plain mapping of names to positions.

    ..note:: Each hand exposes its four actuators; the phalanx joints they drive and the
        virtual gaze connections are left out.
    """

    ANKLE = "Ankle"
    KNEE = "Knee"
    HIP = "Hip"
    NECK_YAW = "Neck_1_Yaw"
    NECK_PITCH = "Neck_2_Pitch"

    LEFT_ARM_1 = "ArmL1_Cla1"
    LEFT_ARM_2 = "ArmL2_Sho1"
    LEFT_ARM_3 = "ArmL3_Sho2"
    LEFT_ARM_4 = "ArmL4_Sho3"
    LEFT_ARM_5 = "ArmL5_Elb1"
    LEFT_ARM_6 = "ArmL6_Elb2"
    LEFT_ARM_7 = "ArmL7_Wrist_Hemisphere_A"
    LEFT_ARM_8 = "ArmL8_Wrist_Hemisphere_B"
    LEFT_HAND_FINGERS = "LeftHandFingers"
    LEFT_HAND_INDEX = "LeftHandIndex"
    LEFT_HAND_THUMB_CIRCUMDUCTION = "LeftHandThumbCircumduction"
    LEFT_HAND_THUMB_FLEXION = "LeftHandThumbFlexion"

    RIGHT_ARM_1 = "ArmR1_Cla1"
    RIGHT_ARM_2 = "ArmR2_Sho1"
    RIGHT_ARM_3 = "ArmR3_Sho2"
    RIGHT_ARM_4 = "ArmR4_Sho3"
    RIGHT_ARM_5 = "ArmR5_Elb1"
    RIGHT_ARM_6 = "ArmR6_Elb2"
    RIGHT_ARM_7 = "ArmR7_Wrist_Hemisphere_A"
    RIGHT_ARM_8 = "ArmR8_Wrist_Hemisphere_B"
    RIGHT_HAND_FINGERS = "RightHandFingers"
    RIGHT_HAND_INDEX = "RightHandIndex"
    RIGHT_HAND_THUMB_CIRCUMDUCTION = "RightHandThumbCircumduction"
    RIGHT_HAND_THUMB_FLEXION = "RightHandThumbFlexion"


@dataclass(eq=False, kw_only=True)
class Armar7LeftThumb(Finger):
    """
    The thumb of the ARMAR-7's left hand.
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
                branch_root=robot_root, name="Hand L Palm_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="Thumb L Tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Armar7LeftRingFinger(Finger):
    """
    The ring finger of the ARMAR-7's left hand.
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
                branch_root=robot_root, name="Hand L Palm_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="Ring L Tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Armar7LeftPinkyFinger(Finger):
    """
    The little finger of the ARMAR-7's left hand.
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
                branch_root=robot_root, name="Hand L Palm_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="Pinky L Tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Armar7LeftMiddleFinger(Finger):
    """
    The middle finger of the ARMAR-7's left hand.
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
                branch_root=robot_root, name="Hand L Palm_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="Middle L Tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Armar7LeftIndexFinger(Finger):
    """
    The index finger of the ARMAR-7's left hand.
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
                branch_root=robot_root, name="Hand L Palm_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="Index L Tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Armar7RightThumb(Finger):
    """
    The thumb of the ARMAR-7's right hand.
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
                branch_root=robot_root, name="Hand R Palm_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="Thumb R Tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Armar7RightRingFinger(Finger):
    """
    The ring finger of the ARMAR-7's right hand.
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
                branch_root=robot_root, name="Hand R Palm_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="Ring R Tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Armar7RightPinkyFinger(Finger):
    """
    The little finger of the ARMAR-7's right hand.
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
                branch_root=robot_root, name="Hand R Palm_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="Pinky R Tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Armar7RightMiddleFinger(Finger):
    """
    The middle finger of the ARMAR-7's right hand.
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
                branch_root=robot_root, name="Hand R Palm_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="Middle R Tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Armar7RightIndexFinger(Finger):
    """
    The index finger of the ARMAR-7's right hand.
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
                branch_root=robot_root, name="Hand R Palm_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="Index R Tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Armar7LeftGripper(
    EndEffector,
    HasFingers[
        Armar7LeftThumb,
        Armar7LeftRingFinger,
        Armar7LeftPinkyFinger,
        Armar7LeftMiddleFinger,
        Armar7LeftIndexFinger,
    ],
):
    """
    The left hand of the ARMAR-7, with five fingers.
    """

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        gripper_joints = self.active_connections

        gripper_open = JointState.from_mapping(
            name=PrefixedName(name=f"{self.name.name}_open", prefix=self.name.name),
            mapping=dict(zip(gripper_joints, [0.0] * len(gripper_joints))),
            state_type=GripperState.OPEN,
        )

        gripper_close = JointState.from_mapping(
            name=PrefixedName(name=f"{self.name.name}_close", prefix=self.name.name),
            mapping=dict(zip(gripper_joints, [1.57] * len(gripper_joints))),
            state_type=GripperState.CLOSE,
        )

        return [gripper_open, gripper_close]

    @property
    def approach_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.Z(reference_frame=self.tool_frame)

    @property
    def closing_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.NEGATIVE_X(reference_frame=self.tool_frame)

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="ArmL8_Wrist_Hemisphere_B_link"
            ),
            tool_frame=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="Hand L TCP_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Armar7RightGripper(
    EndEffector,
    HasFingers[
        Armar7RightThumb,
        Armar7RightRingFinger,
        Armar7RightPinkyFinger,
        Armar7RightMiddleFinger,
        Armar7RightIndexFinger,
    ],
):
    """
    The right hand of the ARMAR-7, with five fingers.
    """

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        gripper_joints = self.active_connections

        gripper_open = JointState.from_mapping(
            name=PrefixedName(name=f"{self.name.name}_open", prefix=self.name.name),
            mapping=dict(zip(gripper_joints, [0.0] * len(gripper_joints))),
            state_type=GripperState.OPEN,
        )

        gripper_close = JointState.from_mapping(
            name=PrefixedName(name=f"{self.name.name}_close", prefix=self.name.name),
            mapping=dict(zip(gripper_joints, [1.57] * len(gripper_joints))),
            state_type=GripperState.CLOSE,
        )

        return [gripper_open, gripper_close]

    @property
    def approach_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.Z(reference_frame=self.tool_frame)

    @property
    def closing_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.NEGATIVE_X(reference_frame=self.tool_frame)

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="ArmR8_Wrist_Hemisphere_B_link"
            ),
            tool_frame=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="Hand R TCP_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Armar7LeftArm(Arm[Armar7LeftGripper]):
    """
    The left arm of the ARMAR-7, ending in its left hand.
    """

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        vals = [0.0, 0.0, 0.25, 0.5, 1.0, 1.0, 0.0, 0.0]
        arm_park = JointState.from_mapping(
            name=PrefixedName(name="left_arm_park", prefix=self.name.name),
            mapping=dict(zip(self.active_connections, vals)),
            state_type=StaticJointState.PARK,
        )
        return [arm_park]

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="CenterArms_fixed_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="ArmL8_Wrist_Hemisphere_B_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Armar7RightArm(Arm[Armar7RightGripper]):
    """
    The right arm of the ARMAR-7, ending in its right hand.
    """

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        vals = [0.0, 0.0, 0.25, -0.5, 1.0, -1.0, 0.0, 0.0]
        arm_park = JointState.from_mapping(
            name=PrefixedName(name="right_arm_park", prefix=self.name.name),
            mapping=dict(zip(self.active_connections, vals)),
            state_type=StaticJointState.PARK,
        )
        return [arm_park]

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="CenterArms_fixed_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="ArmR8_Wrist_Hemisphere_B_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class AzureKinectRGB(RobotCamera[FieldOfViewCameraModel]):
    """
    The RGB camera of the ARMAR-7's Azure Kinect.
    """

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=cls.create_optical_body(
                mounting_body=robot_root._world.get_body_in_branch_by_name(
                    branch_root=robot_root, name="AzureKinect_RGB_link"
                ),
                parent_T_optical=HomogeneousTransformationMatrix3Dimensional(),
            ),
            camera_model=FieldOfViewCameraModel(
                angular_extent=FieldOfView(
                    horizontal_angle=0.99483, vertical_angle=0.75049
                )
            ),
            minimal_height=1.3715,
            maximal_height=1.7365,
            default_camera=True,
        )

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []


@dataclass(eq=False, kw_only=True)
class Armar7Neck(Neck[AzureKinectRGB]):
    """
    The neck of the ARMAR-7, carrying its camera.
    """

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="Neck_Root_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="Head_Root_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Armar7Torso(
    Torso, HasLeftRightArm[Armar7LeftArm, Armar7RightArm], HasNeck[Armar7Neck]
):
    """
    The torso of the ARMAR-7, carrying its arms and its neck.
    """

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        torso_joints = self.active_connections
        torso_low = JointState.from_mapping(
            name=PrefixedName(name="torso_low", prefix=self.name.name),
            mapping=dict(zip(torso_joints, [-0.757037, 1.74533, 2.18166 / 2])),
            state_type=TorsoState.LOW,
        )
        torso_mid = JointState.from_mapping(
            name=PrefixedName(name="torso_mid", prefix=self.name.name),
            mapping=dict(zip(torso_joints, [-0.757037 / 2, 1.74533 / 2, 2.18166 / 4])),
            state_type=TorsoState.MID,
        )
        torso_high = JointState.from_mapping(
            name=PrefixedName(name="torso_high", prefix=self.name.name),
            mapping=dict(zip(torso_joints, [0.0, 0.0, 0.0])),
            state_type=TorsoState.HIGH,
        )
        return [torso_low, torso_mid, torso_high]

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="Platform_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="CenterArms_fixed_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Armar7MobileBase(MobileBase[OmniDrive], HasTorso[Armar7Torso]):
    """
    The omnidirectional base of the ARMAR-7, driving forward along its y-axis.
    """

    @classproperty
    def forward_axis(cls) -> Vector3Dimensional:
        return Vector3Dimensional.Y()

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
                branch_root=robot_root, name="Dummy_Platform_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class Armar7(AbstractRobot, HasMobileBase[Armar7MobileBase]):
    """
    The Armar7 robot built by the KIT.

    https://h2t.iar.kit.edu/397.php
    """

    @classmethod
    def get_ros_file_path(cls) -> str:
        return "package://iai_kit_armar7/urdf/Armar7.urdf"

    @classmethod
    def _get_root_body_name(cls) -> str:
        return "root"

    def _setup_collision_rules(self):
        pass

    def _setup_velocity_limits(self):
        pass
