"""
The Tracy robot: its topics, controllers, joints, grippers and other robot parts.
"""

from __future__ import annotations

# %% Imports
import os
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from importlib.resources import files
from pathlib import Path
from typing_extensions import Self

from krrood.patterns.classproperty import classproperty


from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidExternalCollisions,
    AvoidSelfCollisions,
)
from semantic_digital_twin.collision_checking.collision_srdf import CollisionSRDF
from semantic_digital_twin.datastructures.definitions import (
    JointName,
    GripperState,
    StaticJointState,
)
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_part_mixins import (
    HasLeftRightArm,
    HasEndEffector,
    HasMountingTable,
    HasSensors,
)
from semantic_digital_twin.robots.robot_parts import (
    AbstractRobot,
    MountingTable,
    RobotCamera,
    EndEffector,
    Finger,
)
from semantic_digital_twin.datastructures.camera_model import FieldOfViewCameraModel
from semantic_digital_twin.robots.robotiq_85_gripper import (
    HasParallelGripperCommandServer,
    Robotiq85Gripper,
)
from semantic_digital_twin.robots.ur10e_arm import UR10eArm
from semantic_digital_twin.datastructures.field_of_view import FieldOfView
from krrood_spatial_math.spatial_types import Vector3Dimensional
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

# %% Robot parts


class TracyTopic(StrEnum):
    """
    Topics the Tracy publishes the state of its parts on.

    Each arm and each gripper runs its own controller, so each publishes its joints
    separately instead of the one topic most robots use.
    """

    LEFT_ARM_JOINT_STATES = "left_arm/joint_states"
    RIGHT_ARM_JOINT_STATES = "right_arm/joint_states"
    LEFT_GRIPPER_JOINT_STATES = "left_gripper/joint_states"
    RIGHT_GRIPPER_JOINT_STATES = "right_gripper/joint_states"


class TracyControllerManager(StrEnum):
    """
    The ros2_control controller managers of the Tracy, one per arm.
    """

    LEFT_ARM = "left_arm/controller_manager"
    RIGHT_ARM = "right_arm/controller_manager"


class TracyController(StrEnum):
    """
    The ros2_control controllers of the Tracy, as its controller managers name them.
    """

    FORWARD_VELOCITY = "forward_velocity_controller"
    """
    Commands the joint velocities of one arm; each arm's controller manager loads one.
    """


class TracyParallelGripperCommandTopic(StrEnum):
    """
    The names the drivers of the Tracy's grippers serve their parallel gripper command
    actions under, one driver per gripper.
    """

    LEFT_GRIPPER = "left_gripper/robotiq_gripper_controller/gripper_cmd"
    RIGHT_GRIPPER = "right_gripper/robotiq_gripper_controller/gripper_cmd"


class TracyJoint(JointName):
    """
    Names of the Tracy's commandable connections, as spelled in its URDF.

    Members are usable wherever a connection name is expected, so a configuration keyed by
    them stays a plain mapping of names to positions.

    ..note:: Connections that no controller commands, such as the grippers' inner knuckle
        and finger tip joints, are left out.
    """

    LEFT_SHOULDER_PAN = "left_shoulder_pan_joint"
    LEFT_SHOULDER_LIFT = "left_shoulder_lift_joint"
    LEFT_ELBOW = "left_elbow_joint"
    LEFT_WRIST_1 = "left_wrist_1_joint"
    LEFT_WRIST_2 = "left_wrist_2_joint"
    LEFT_WRIST_3 = "left_wrist_3_joint"
    LEFT_GRIPPER_LEFT_KNUCKLE = "left_robotiq_85_left_knuckle_joint"
    LEFT_GRIPPER_RIGHT_KNUCKLE = "left_robotiq_85_right_knuckle_joint"

    RIGHT_SHOULDER_PAN = "right_shoulder_pan_joint"
    RIGHT_SHOULDER_LIFT = "right_shoulder_lift_joint"
    RIGHT_ELBOW = "right_elbow_joint"
    RIGHT_WRIST_1 = "right_wrist_1_joint"
    RIGHT_WRIST_2 = "right_wrist_2_joint"
    RIGHT_WRIST_3 = "right_wrist_3_joint"
    RIGHT_GRIPPER_LEFT_KNUCKLE = "right_robotiq_85_left_knuckle_joint"
    RIGHT_GRIPPER_RIGHT_KNUCKLE = "right_robotiq_85_right_knuckle_joint"


@dataclass(eq=False, kw_only=True)
class TracyLeftGripperLeftFinger(Finger):
    """
    The left finger of Tracy's left gripper.
    """

    @classproperty
    def topic_name(cls) -> str:
        """
        The topic the gripper this finger belongs to publishes its joints on.
        """
        return TracyTopic.LEFT_GRIPPER_JOINT_STATES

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
                branch_root=robot_root, name="left_robotiq_85_left_knuckle_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_robotiq_85_left_finger_tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TracyLeftGripperRightFinger(Finger):
    """
    The right finger of Tracy's left gripper.
    """

    @classproperty
    def topic_name(cls) -> str:
        """
        The topic the gripper this finger belongs to publishes its joints on.
        """
        return TracyTopic.LEFT_GRIPPER_JOINT_STATES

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
                branch_root=robot_root, name="left_robotiq_85_right_knuckle_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_robotiq_85_right_finger_tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TracyRightGripperLeftFinger(Finger):
    """
    The left finger of Tracy's right gripper.
    """

    @classproperty
    def topic_name(cls) -> str:
        """
        The topic the gripper this finger belongs to publishes its joints on.
        """
        return TracyTopic.RIGHT_GRIPPER_JOINT_STATES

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
                branch_root=robot_root, name="right_robotiq_85_left_knuckle_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_robotiq_85_left_finger_tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TracyRightGripperRightFinger(Finger):
    """
    The right finger of Tracy's right gripper.
    """

    @classproperty
    def topic_name(cls) -> str:
        """
        The topic the gripper this finger belongs to publishes its joints on.
        """
        return TracyTopic.RIGHT_GRIPPER_JOINT_STATES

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
                branch_root=robot_root, name="right_robotiq_85_right_knuckle_link"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_robotiq_85_right_finger_tip_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TracyLeftGripper(
    Robotiq85Gripper[TracyLeftGripperLeftFinger, TracyLeftGripperRightFinger],
    HasParallelGripperCommandServer,
):
    """
    The Robotiq 85 gripper on Tracy's left arm.
    """

    @classproperty
    def parallel_gripper_command_topic(cls) -> str:
        return TracyParallelGripperCommandTopic.LEFT_GRIPPER

    @property
    def commanded_connection(self) -> ActiveConnection1DOF:
        return self.knuckle_joint

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        left_gripper_joints = [
            self._world.get_connection_by_name(
                name=TracyJoint.LEFT_GRIPPER_LEFT_KNUCKLE
            ),
            self._world.get_connection_by_name(
                name=TracyJoint.LEFT_GRIPPER_RIGHT_KNUCKLE
            ),
        ]

        gripper_open = JointState.from_mapping(
            name=PrefixedName(name="left_gripper_open", prefix=self.name.name),
            mapping=dict(zip(left_gripper_joints, [0.0, 0.0])),
            state_type=GripperState.OPEN,
        )

        gripper_close = JointState.from_mapping(
            name=PrefixedName(name="left_gripper_close", prefix=self.name.name),
            mapping=dict(
                zip(
                    left_gripper_joints,
                    [
                        0.8,
                        -0.8,
                    ],
                )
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
                branch_root=robot_root, name="left_robotiq_85_base_link"
            ),
            tool_frame=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="l_gripper_tool_frame"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TracyRightGripper(
    Robotiq85Gripper[TracyRightGripperLeftFinger, TracyRightGripperRightFinger],
    HasParallelGripperCommandServer,
):
    """
    The Robotiq 85 gripper on Tracy's right arm.
    """

    @classproperty
    def parallel_gripper_command_topic(cls) -> str:
        return TracyParallelGripperCommandTopic.RIGHT_GRIPPER

    @property
    def commanded_connection(self) -> ActiveConnection1DOF:
        return self.knuckle_joint

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        right_gripper_joints = [
            self._world.get_connection_by_name(
                name=TracyJoint.RIGHT_GRIPPER_LEFT_KNUCKLE
            ),
            self._world.get_connection_by_name(
                name=TracyJoint.RIGHT_GRIPPER_RIGHT_KNUCKLE
            ),
        ]

        gripper_open = JointState.from_mapping(
            name=PrefixedName(name="right_gripper_open", prefix=self.name.name),
            mapping=dict(zip(right_gripper_joints, [0.0, 0.0])),
            state_type=GripperState.OPEN,
        )

        gripper_close = JointState.from_mapping(
            name=PrefixedName(name="right_gripper_close", prefix=self.name.name),
            mapping=dict(zip(right_gripper_joints, [0.8, -0.8])),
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
                branch_root=robot_root, name="right_robotiq_85_base_link"
            ),
            tool_frame=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="r_gripper_tool_frame"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TracyLeftArm(UR10eArm[TracyLeftGripper]):
    """
    Tracy's left UR10e arm, ending in its left gripper.
    """

    @classproperty
    def topic_name(cls) -> str:
        """
        The topic this arm's controller publishes its joints on.
        """
        return TracyTopic.LEFT_ARM_JOINT_STATES

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        connections = self.active_connections
        arm_park = JointState.from_mapping(
            name=PrefixedName(name="left_arm_park", prefix=self.name.name),
            mapping=dict(zip(connections, [2.62, -1.035, 1.13, -0.966, -0.88, 2.07])),
            state_type=StaticJointState.PARK,
        )
        return [arm_park]

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="table"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="left_wrist_3_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TracyRightArm(UR10eArm[TracyRightGripper]):
    """
    Tracy's right UR10e arm, ending in its right gripper.
    """

    @classproperty
    def topic_name(cls) -> str:
        """
        The topic this arm's controller publishes its joints on.
        """
        return TracyTopic.RIGHT_ARM_JOINT_STATES

    def setup_hardware_interfaces(self) -> None:
        self._setup_hardware_interfaces_for_active_connections()

    def setup_joint_states(self) -> list[JointState]:
        connections = self.active_connections
        arm_park = JointState.from_mapping(
            name=PrefixedName(name="right_arm_park", prefix=self.name.name),
            mapping=dict(zip(connections, [3.72, -2.07, -1.17, 4.0, 0.82, 0.75])),
            state_type=StaticJointState.PARK,
        )
        return [arm_park]

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(
            root=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="table"
            ),
            tip=robot_root._world.get_body_in_branch_by_name(
                branch_root=robot_root, name="right_wrist_3_link"
            ),
        )


@dataclass(eq=False, kw_only=True)
class TracyCamera(RobotCamera[FieldOfViewCameraModel]):
    """
    Tracy's fixed camera rooted at its calibrated camera link.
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
                branch_root=robot_root, name="camera_link"
            ),
            camera_model=FieldOfViewCameraModel(
                angular_extent=FieldOfView(horizontal_angle=1.047, vertical_angle=0.785)
            ),
            minimal_height=0.8,
            maximal_height=1.7,
            default_camera=True,
        )


@dataclass(eq=False, kw_only=True)
class TracyTable(MountingTable):
    """
    The table Tracy's arms are bolted onto.
    """

    @property
    def top_z(self) -> float:
        """
        Height of the table top above the world root, in metres.
        """
        tabletop = max(
            self.root.collision, key=lambda shape: shape.scale.x * shape.scale.y
        )
        root_transform_table = self._world.compute_forward_kinematics_np(
            root=self._world.root, tip=self.root
        )
        return float(
            root_transform_table[2, 3]
            + tabletop.origin.to_np()[2, 3]
            + tabletop.scale.z / 2
        )


@dataclass(eq=False, kw_only=True)
class Tracy(
    AbstractRobot,
    HasLeftRightArm[TracyLeftArm, TracyRightArm],
    HasSensors[TracyCamera],
    HasMountingTable[TracyTable],
):
    """
    The dual UR10 arm setup used in the TraceBot project.

    https://vib.ai.uni-bremen.de/page/comingsoon/the-tracebot-laboratory/
    """

    @classmethod
    def get_ros_file_path(cls) -> str:
        return "package://iai_tracy_description/urdf/tracy.urdf.xacro"

    @classmethod
    def _get_root_body_name(cls) -> str:
        return "table"

    def _setup_collision_rules(self) -> None:
        srdf_path = os.path.join(
            Path(files("semantic_digital_twin")).parent.parent,
            "resources",
            "collision_configs",
            "tracy.srdf",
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
        """
        Slow the arms down to 0.2 rad/s at their fastest joint, keeping the joints'
        proportions.

        The grippers keep the description's own limits: a finger is no danger at that
        speed, and scaling it down with the arms would leave it too slow to close within
        a motion.
        """
        end_effector_connections = {
            connection
            for arm in self.all_arms
            for connection in arm.end_effector.active_connections
        }
        arm_connections = [
            connection
            for connection in self._one_dof_connections
            if connection not in end_effector_connections
        ]
        fastest_arm_velocity = max(
            connection.raw_dof.limits.upper.velocity for connection in arm_connections
        )
        arm_scale = min(1.0, 0.2 / fastest_arm_velocity)
        self.tighten_dof_velocity_limits_of_1dof_connections(
            new_limits={
                connection: connection.raw_dof.limits.upper.velocity
                * (arm_scale if connection in arm_connections else 1.0)
                for connection in self._one_dof_connections
            }
        )

    @property
    def all_end_effectors(self) -> list[EndEffector]:
        return [self.left_arm.end_effector, self.right_arm.end_effector]
