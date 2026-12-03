"""
The Rollin' Justin robot: its joints and robot parts.
"""

from __future__ import annotations

# %% Imports
from abc import ABC
from dataclasses import dataclass
from typing_extensions import Self

from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.datastructures.definitions import (
    JointName,
    GripperState,
    StaticJointState,
    TorsoState,
)
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_part_mixins import (
    HasLeftRightArm,
    HasNeck,
    HasTorso,
    HasMobileBase,
    HasFingers,
    TGenericFingerOtherThanThumb,
)
from semantic_digital_twin.world_description.connections import OmniDrive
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
from semantic_digital_twin.datastructures.camera_model import FieldOfViewCameraModel
from semantic_digital_twin.datastructures.field_of_view import FieldOfView
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

# %% Robot parts


class JustinJoint(JointName):
    """
    Names of the Justin's commandable connections, as spelled in its URDF.

    Members are usable wherever a connection name is expected, so a configuration keyed by
    them stays a plain mapping of names to positions.

    ..note:: Each finger's distal joint follows its middle joint and is left out.
    """

    TORSO_1 = "torso1_joint"
    TORSO_2 = "torso2_joint"
    TORSO_3 = "torso3_joint"
    TORSO_4 = "torso4_joint"
    HEAD_1 = "head1_joint"
    HEAD_2 = "head2_joint"

    LEFT_ARM_1 = "left_arm1_joint"
    LEFT_ARM_2 = "left_arm2_joint"
    LEFT_ARM_3 = "left_arm3_joint"
    LEFT_ARM_4 = "left_arm4_joint"
    LEFT_ARM_5 = "left_arm5_joint"
    LEFT_ARM_6 = "left_arm6_joint"
    LEFT_ARM_7 = "left_arm7_joint"
    LEFT_THUMB_1 = "left_1thumb1_joint"
    LEFT_THUMB_2 = "left_1thumb2_joint"
    LEFT_THUMB_3 = "left_1thumb3_joint"
    LEFT_INDEX_1 = "left_2tip1_joint"
    LEFT_INDEX_2 = "left_2tip2_joint"
    LEFT_INDEX_3 = "left_2tip3_joint"
    LEFT_MIDDLE_1 = "left_3middle1_joint"
    LEFT_MIDDLE_2 = "left_3middle2_joint"
    LEFT_MIDDLE_3 = "left_3middle3_joint"
    LEFT_RING_1 = "left_4ring1_joint"
    LEFT_RING_2 = "left_4ring2_joint"
    LEFT_RING_3 = "left_4ring3_joint"

    RIGHT_ARM_1 = "right_arm1_joint"
    RIGHT_ARM_2 = "right_arm2_joint"
    RIGHT_ARM_3 = "right_arm3_joint"
    RIGHT_ARM_4 = "right_arm4_joint"
    RIGHT_ARM_5 = "right_arm5_joint"
    RIGHT_ARM_6 = "right_arm6_joint"
    RIGHT_ARM_7 = "right_arm7_joint"
    RIGHT_THUMB_1 = "right_1thumb1_joint"
    RIGHT_THUMB_2 = "right_1thumb2_joint"
    RIGHT_THUMB_3 = "right_1thumb3_joint"
    RIGHT_INDEX_1 = "right_2tip1_joint"
    RIGHT_INDEX_2 = "right_2tip2_joint"
    RIGHT_INDEX_3 = "right_2tip3_joint"
    RIGHT_MIDDLE_1 = "right_3middle1_joint"
    RIGHT_MIDDLE_2 = "right_3middle2_joint"
    RIGHT_MIDDLE_3 = "right_3middle3_joint"
    RIGHT_RING_1 = "right_4ring1_joint"
    RIGHT_RING_2 = "right_4ring2_joint"
    RIGHT_RING_3 = "right_4ring3_joint"


@dataclass(eq=False, kw_only=True)
class JustinLeftThumb(Finger):
    """
    The thumb of Justin's left hand.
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
                branch_root=robot_root, name="left_1thumb_base"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_1thumb4"
            ),
        )


@dataclass(eq=False, kw_only=True)
class JustinLeftIndexFinger(Finger):
    """
    The index finger of Justin's left hand.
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
                branch_root=robot_root, name="left_2tip_base"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_2tip4"
            ),
        )


@dataclass(eq=False, kw_only=True)
class JustinLeftMiddleFinger(Finger):
    """
    The middle finger of Justin's left hand.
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
                branch_root=robot_root, name="left_3middle_base"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_3middle4"
            ),
        )


@dataclass(eq=False, kw_only=True)
class JustinLeftRingFinger(Finger):
    """
    The ring finger of Justin's left hand.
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
                branch_root=robot_root, name="left_4ring_base"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_4ring4"
            ),
        )


@dataclass(eq=False, kw_only=True)
class JustinRightThumb(Finger):
    """
    The thumb of Justin's right hand.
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
                branch_root=robot_root, name="right_1thumb_base"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_1thumb4"
            ),
        )


@dataclass(eq=False, kw_only=True)
class JustinRightIndexFinger(Finger):
    """
    The index finger of Justin's right hand.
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
                branch_root=robot_root, name="right_2tip_base"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_2tip4"
            ),
        )


@dataclass(eq=False, kw_only=True)
class JustinRightMiddleFinger(Finger):
    """
    The middle finger of Justin's right hand.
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
                branch_root=robot_root, name="right_3middle_base"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_3middle4"
            ),
        )


@dataclass(eq=False, kw_only=True)
class JustinRightRingFinger(Finger):
    """
    The ring finger of Justin's right hand.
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
                branch_root=robot_root, name="right_4ring_base"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_4ring4"
            ),
        )


@dataclass(eq=False, kw_only=True)
class JustinLeftHand(
    EndEffector,
    HasFingers[
        JustinLeftThumb,
        JustinLeftIndexFinger,
        JustinLeftMiddleFinger,
        JustinLeftRingFinger,
    ],
):
    """
    The left hand of Justin, with four fingers.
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
            mapping=dict(zip(gripper_joints, [1.0] * len(gripper_joints))),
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
                branch_root=robot_root, name="left_arm7"
            ),
            tool_frame=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="l_gripper_tool_frame"
            ),
        )


@dataclass(eq=False, kw_only=True)
class JustinRightHand(
    EndEffector,
    HasFingers[
        JustinRightThumb,
        JustinRightRingFinger,
        JustinRightIndexFinger,
        JustinRightMiddleFinger,
    ],
):
    """
    The right hand of Justin, with four fingers.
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
            mapping=dict(zip(gripper_joints, [1.0] * len(gripper_joints))),
            state_type=GripperState.CLOSE,
        )

        return [gripper_open, gripper_close]

    @property
    def approach_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.Z(reference_frame=self.tool_frame)

    @property
    def closing_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.X(reference_frame=self.tool_frame)

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_arm7"
            ),
            tool_frame=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="r_gripper_tool_frame"
            ),
        )


@dataclass(eq=False, kw_only=True)
class JustinLeftArm(Arm[JustinLeftHand]):
    """
    The left arm of Justin, ending in its left hand.
    """

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        arm_park = JointState.from_mapping(
            name=PrefixedName(name="left_arm_park", prefix=self.name.name),
            mapping=dict(
                zip(self.active_connections, [0.0] * len(self.active_connections))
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
                branch_root=robot_root, name="base_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_arm7"
            ),
        )


@dataclass(eq=False, kw_only=True)
class JustinRightArm(Arm[JustinRightHand]):
    """
    The right arm of Justin, ending in its right hand.
    """

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        arm_park = JointState.from_mapping(
            name=PrefixedName(name="right_arm_park", prefix=self.name.name),
            mapping=dict(
                zip(self.active_connections, [0.0] * len(self.active_connections))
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
                branch_root=robot_root, name="base_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_arm7"
            ),
        )


@dataclass(eq=False, kw_only=True)
class JustinCamera(RobotCamera[FieldOfViewCameraModel]):
    """
    The camera in Justin's head.
    """

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=cls.create_optical_body(
                mounting_body=robot_root._world.get_body_in_branch_by_name(
                    branch_root=robot_root, name="head2"
                ),
                parent_T_optical=HomogeneousTransformationMatrix3Dimensional(),
            ),
            camera_model=FieldOfViewCameraModel(
                angular_extent=FieldOfView(
                    horizontal_angle=0.99483, vertical_angle=0.75049
                )
            ),
            minimal_height=0.75049,
            maximal_height=0.99483,
            default_camera=True,
        )

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []


@dataclass(eq=False, kw_only=True)
class JustinNeck(Neck[JustinCamera]):
    """
    The neck of Justin, carrying its camera.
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
                branch_root=robot_root, name="torso4"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="head2"
            ),
        )


@dataclass(eq=False, kw_only=True)
class JustinTorso(
    Torso, HasLeftRightArm[JustinLeftArm, JustinRightArm], HasNeck[JustinNeck]
):
    """
    The torso of Justin, carrying its arms and its neck.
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
                branch_root=robot_root, name="base_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="torso4"
            ),
        )


@dataclass(eq=False, kw_only=True)
class JustinMobileBase(MobileBase[OmniDrive], HasTorso[JustinTorso]):
    """
    The omnidirectional base of Justin, with its torso.
    """

    @classproperty
    def forward_axis(cls) -> Vector3Dimensional:
        return Vector3Dimensional.X()

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="base_link"
            ),
        )

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []


@dataclass(eq=False, kw_only=True)
class Justin(AbstractRobot, HasMobileBase[JustinMobileBase]):
    """
    The Justin robot built by the DLR.

    https://www.dlr.de/en/rm/research/robotic-systems/humanoids/rollin-justin
    """

    def _setup_collision_rules(self):
        pass

    @classmethod
    def get_ros_file_path(cls) -> str:
        return "package://iai_dlr_rollin_justin/urdf/rollin_justin.urdf"

    @classmethod
    def _get_root_body_name(cls) -> str:
        return "base_footprint"
