"""
The DAiSy dual-arm robot: its semantic parts, joint names, controllers and griplink
grippers.
"""

from __future__ import annotations

# %% Imports
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from importlib.resources import files
from pathlib import Path
from typing_extensions import Self

from krrood.patterns.classproperty import classproperty

from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
    AvoidCollisionBetweenGroups,
    AvoidExternalCollisions,
    AvoidSelfCollisions,
)
from semantic_digital_twin.adapters.srdf import CollisionSRDF
from semantic_digital_twin.datastructures.definitions import (
    JointName,
    GripperState,
    StaticJointState,
)
from semantic_digital_twin.datastructures.camera_model import FieldOfViewCameraModel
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
)
from semantic_digital_twin.robots.robot_parts import (
    AbstractRobot,
    Arm,
    EndEffector,
    Finger,
    RobotCamera,
)
from krrood_image.color import Color
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import (
    Body,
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


class DAiSyFingerName(StrEnum):
    """
    Names of the DAiSy's fingers, which the names of their links in its URDF start with.
    """

    LEFT_GRIPPER_LEFT = "left_gripper_left_finger"
    LEFT_GRIPPER_RIGHT = "left_gripper_right_finger"
    RIGHT_GRIPPER_LEFT = "right_gripper_left_finger"
    RIGHT_GRIPPER_RIGHT = "right_gripper_right_finger"


@dataclass(eq=False, kw_only=True)
class DAiSyFinger(Finger, ABC):
    """
    A finger of one of the DAiSy's grippers, whose tip is the pad it grips with.

    The URDF has no link for the pad, only one mesh for the whole fingertip and its
    mount, so the pad is a fully transparent body added to the world.
    """

    @classproperty
    @abstractmethod
    def finger_name(cls) -> DAiSyFingerName:
        """
        The name of this finger in the URDF.
        """

    @classproperty
    def pad_scale(cls) -> Scale:
        """
        The size of the pad in metres: its width, its thickness and its length towards
        the end of the finger.
        """
        return Scale(x=0.02, y=0.002, z=0.016)

    @classproperty
    def fingertip_T_pad(cls) -> HomogeneousTransformationMatrix3Dimensional:
        """
        The centre of the pad, whose outer face lies on the gripping surface of the
        fingertip's mesh.
        """
        return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            y=-0.011, z=0.07
        )

    @classproperty
    def travel_until_pads_meet(cls) -> float:
        """
        How far each finger travels from its open position until the pads of a gripper
        touch, in metres.
        """
        return 0.041

    def setup_hardware_interfaces(self) -> None:
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        world = robot_root._world
        return cls(
            root=world.get_body_in_branch_by_name(
                branch_root=robot_root, name=f"{cls.finger_name}_link"
            ),
            tip=cls.add_pad_to_fingertip(
                fingertip=world.get_body_in_branch_by_name(
                    branch_root=robot_root, name=f"{cls.finger_name}_tip_link"
                )
            ),
        )

    @classmethod
    def add_pad_to_fingertip(cls, *, fingertip: Body) -> Body:
        """
        :param fingertip: The body of the fingertip's mesh, in the robot's world.
        :return: The pad, a new body fixed to ``fingertip``.
        """
        pad = Body(
            name=PrefixedName(
                name=f"{cls.finger_name}_pad", prefix=fingertip.name.prefix
            ),
            collision=ShapeCollection(
                shapes=[Box(scale=cls.pad_scale, color=Color(opacity=0.0))]
            ),
        )
        with fingertip._world.modify_world():
            fingertip._world.add_connection(
                connection=FixedConnection(
                    parent=fingertip,
                    child=pad,
                    parent_T_connection_expression=cls.fingertip_T_pad.copy_with_new_reference_frames(
                        new_reference_frame=fingertip, new_child_frame=pad
                    ),
                )
            )
        return pad


@dataclass(eq=False, kw_only=True)
class DAiSyLeftGripperLeftFinger(DAiSyFinger):
    """
    The left finger of the DAiSy's left gripper.
    """

    @classproperty
    def finger_name(cls) -> DAiSyFingerName:
        return DAiSyFingerName.LEFT_GRIPPER_LEFT


@dataclass(eq=False, kw_only=True)
class DAiSyLeftGripperRightFinger(DAiSyFinger):
    """
    The right finger of the DAiSy's left gripper.
    """

    @classproperty
    def finger_name(cls) -> DAiSyFingerName:
        return DAiSyFingerName.LEFT_GRIPPER_RIGHT


@dataclass(eq=False, kw_only=True)
class DAiSyRightGripperLeftFinger(DAiSyFinger):
    """
    The left finger of the DAiSy's right gripper.
    """

    @classproperty
    def finger_name(cls) -> DAiSyFingerName:
        return DAiSyFingerName.RIGHT_GRIPPER_LEFT


@dataclass(eq=False, kw_only=True)
class DAiSyRightGripperRightFinger(DAiSyFinger):
    """
    The right finger of the DAiSy's right gripper.
    """

    @classproperty
    def finger_name(cls) -> DAiSyFingerName:
        return DAiSyFingerName.RIGHT_GRIPPER_RIGHT


@dataclass(eq=False, kw_only=True)
class DAiSyLeftGripper(
    GriplinkGripper,
    HasTwoFingers[DAiSyLeftGripperLeftFinger, DAiSyLeftGripperRightFinger],
):
    """
    The left gripper of the DAiSy, commanded through Griplink.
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
        where their pads meet.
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
            mapping=dict(
                zip(left_gripper_joints, [DAiSyFinger.travel_until_pads_meet])
            ),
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
                branch_root=robot_root, name="left_gripper_base_link"
            ),
            tool_frame=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_gripper_tool_frame"
            ),
        )


@dataclass(eq=False, kw_only=True)
class DAiSyRightGripper(
    GriplinkGripper,
    HasTwoFingers[DAiSyRightGripperLeftFinger, DAiSyRightGripperRightFinger],
):
    """
    The right gripper of the DAiSy, commanded through Griplink.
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
        where their pads meet.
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
            mapping=dict(
                zip(right_gripper_joints, [DAiSyFinger.travel_until_pads_meet])
            ),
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
                branch_root=robot_root, name="right_gripper_base_link"
            ),
            tool_frame=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_gripper_tool_frame"
            ),
        )


@dataclass(eq=False, kw_only=True)
class DAiSyLeftArm(Arm[DAiSyLeftGripper]):
    """
    The left arm of the DAiSy, ending in its left gripper.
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
class DAiSyRightArm(Arm[DAiSyRightGripper]):
    """
    The right arm of the DAiSy, ending in its right gripper.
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

        # The robot does not list the pads among its bodies before its setup is complete.
        pads = [
            finger.tip
            for end_effector in self.all_end_effectors
            for finger in end_effector.fingers
        ]
        self._world.collision_manager.add_ignore_collision_rule(
            rule=AllowCollisionBetweenGroups(
                body_group_a=pads, body_group_b=[*self.bodies_with_collision, *pads]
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
