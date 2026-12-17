"""
The parts a robot is made of: kinematic chains, sensors, cameras, fingers and the like.
"""

from __future__ import annotations

import inspect
import logging
import os
import types
from abc import ABC, abstractmethod
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing_extensions import (
    TYPE_CHECKING,
    Any,
    Generic,
    Self,
    TypeVar,
    Union,
    Unpack,
    get_args,
    get_origin,
)
from uuid import UUID

import numpy as np
from krrood.class_diagrams.collection_kind import CollectionKind
from krrood.class_diagrams.attribute_introspector import (
    DataclassOnlyIntrospector,
)
from krrood.entity_query_language.factories import a, contains, entity, variable
from krrood.patterns.classproperty import classproperty
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.utils import get_generic_type_parameters
from semantic_digital_twin.adapters.srdf import CollisionSRDF
from semantic_digital_twin.datastructures.camera_model import (
    CameraModel,
    CameraModality,
    CameraRange,
)
from semantic_digital_twin.datastructures.camera_resolution import CameraResolution
from semantic_digital_twin.adapters.package_resolver import CompositePathResolver
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.datastructures.definitions import (
    GripperState,
    JointStateType,
)
from semantic_digital_twin.datastructures.field_of_view import FieldOfView
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.datastructures.robots.gripper_configuration import (
    GripperConfiguration,
    GripperStateConfiguration,
)
from semantic_digital_twin.exceptions import (
    CopiedWorldDiffersFromOriginalError,
    DuplicateRobotAssignmentsError,
    GraspForceBeyondGripper,
    GripperAxesNotPerpendicular,
    MissingDefaultCameraError,
    MoreThanOneBodyHeld,
    NoJointStateWithType,
    NothingHeld,
    PathResolutionError,
    RobotPartBelongsToAnotherRobotError,
    UselessConceptError,
)
from semantic_digital_twin.input_synchronization import InputSynchronizer
from semantic_digital_twin.robots.exceptions import (
    MissingDriveConnectionError,
    RobotDescriptionMissingError,
)
from semantic_digital_twin.robots.input_source import (
    BasePoseSource,
    JointPositionSource,
    RobotTopic,
    SimulatedBasePoseSource,
    SimulatedJointPositionSource,
)
from semantic_digital_twin.robots.robot_part_mixins import (
    HasEndEffector,
    HasInputSource,
    HasLeftRightArm,
    HasSensors,
    RobotPartMixin,
    TGenericEndEffector,
    TGenericInputSource,
    TGenericSensors,
)
from semantic_digital_twin.semantic_annotations.mixins import (
    HasRootBody,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Agent,
    Table,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    RotationMatrix,
    Vector3Dimensional,
)
from semantic_digital_twin.world_description.derivatives import DerivativeMap
from krrood_spatial_math.spatial_types import Point3Dimensional, Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.world_description.connection_properties import JointServo
from semantic_digital_twin.world_description.connections import (
    ActiveConnection,
    ActiveConnection1DOF,
    FixedConnection,
    ScrewAxisConnection,
    WheeledDrive,
)
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedom,
)
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.world_description.geometry import (
    Scale,
    VolumetricBoundingBox,
)
from semantic_digital_twin.world_description.connection_properties import (
    DriveServos,
    DriveVelocityLimits,
    JointDrive,
    JointServo,
)
from semantic_digital_twin.world_description.world_entity import (
    Body,
    GravityCompensation,
    KinematicStructureEntity,
    Connection,
    Actuator,
    PositionServo,
    VelocityServo,
)
from semantic_digital_twin.world_description.world_modification import (
    synchronized_attribute_modification,
)

if TYPE_CHECKING:
    from rclpy.node import Node

    from semantic_digital_twin.specifications.connections import ConnectionSpecification
    from semantic_digital_twin.specifications.kinematic_structure_entities import (
        BodySpecification,
    )
    from semantic_digital_twin.world import World
else:
    World = Any

logger = logging.getLogger("semantic_digital_twin")


@dataclass(eq=False, kw_only=True)
class HasRobotParts(ABC):
    """
    Mixin for semantic annotations that have robot parts assigned to them.

    Provides methods for robot part aggregation, as well as handling the automatic setup
    of robot parts.
    """

    @property
    def _robot_parts(self) -> list[AbstractRobotPart]:
        """
        Serves as a generic interface to access all robot parts assigned to a robot
        part.

        Returns a list of all robot parts assigned directly to this robot part.
        """
        return self._aggregate_robot_parts(seen=set())

    def _aggregate_robot_parts(self, *, seen: set[UUID]) -> list[AbstractRobotPart]:
        """
        Recursively aggregates all robot parts assigned to this robot part, including
        itself if it is a robot part.

        Uses a set of seen UUIDs to avoid infinite recursion in case of cyclic
        references and duplicates.
        """
        introspector = DataclassOnlyIntrospector()
        robot_parts = []

        if isinstance(self, AbstractRobotPart):
            if self.id in seen:
                return []
            seen.add(self.id)
            robot_parts.append(self)

        for field_ in introspector.discover(owner_cls=self.__class__):
            value = getattr(self, field_.public_name)

            if isinstance(value, CollectionKind.ELEMENT_SEQUENCE.value):
                for robot_part in value:
                    if not isinstance(robot_part, HasRobotParts):
                        continue
                    robot_parts.extend(robot_part._aggregate_robot_parts(seen=seen))
            elif isinstance(value, HasRobotParts):
                robot_parts.extend(value._aggregate_robot_parts(seen=seen))

        return robot_parts

    def setup_robot_part_semantic_annotations(self) -> None:
        """
        Automatically discovers and initializes sub-parts by introspecting dataclass
        fields.
        """
        introspector = DataclassOnlyIntrospector()

        for attr in introspector.discover(owner_cls=self.__class__):
            field_name = attr.public_name
            field_type = attr.field.type

            origin = get_origin(field_type)
            args = get_args(field_type)

            if origin in CollectionKind.ELEMENT_SEQUENCE.value and args:
                self._initialize_list_field(
                    field_name=field_name, types_to_initialize=args
                )

            elif (
                inspect.isclass(field_type)
                and issubclass(field_type, AbstractRobotPart)
                and not inspect.isabstract(field_type)
                and getattr(self, field_name) is None
            ):
                # Each robot part is only initialized once
                if any(type(item) is field_type for item in self._robot_parts):
                    continue

                part = field_type.setup_default_configuration_in_world_below_robot_root(
                    robot_root=self.root
                )
                setattr(self, field_name, part)
                # Recursive call to trigger initialization for child part's fields
                part.setup_robot_part_semantic_annotations()

    def _initialize_list_field(
        self, *, field_name: str, types_to_initialize: list[Any]
    ) -> None:
        """
        Helper to initialize all parts matching item_type and append them to a list
        field.

        :param field_name: Name of the list field to initialize
        :param types_to_initialize: List of types to initialize in the field
        """
        current_list = getattr(self, field_name)
        if not isinstance(current_list, list):
            current_list = []
            setattr(self, field_name, current_list)

        for concrete_type in types_to_initialize:
            if get_origin(concrete_type) in [Union, types.UnionType]:
                self._initialize_list_field(
                    field_name=field_name, types_to_initialize=get_args(concrete_type)
                )
                continue

            if (
                inspect.isclass(concrete_type)
                and issubclass(concrete_type, AbstractRobotPart)
                and not inspect.isabstract(concrete_type)
            ):
                if any(type(item) is concrete_type for item in self._robot_parts):
                    continue

                part = (
                    concrete_type.setup_default_configuration_in_world_below_robot_root(
                        robot_root=self.root
                    )
                )
                current_list.append(part)
                # Recursive call for nested robot parts
                part.setup_robot_part_semantic_annotations()


@dataclass(eq=False, kw_only=True)
class AbstractRobotPart(HasRootBody, HasRobotParts, ABC):
    """
    Abstract base class for all robot parts.

    A robot part is a part of a robot that can have its own kinematic structure and
    hardware interfaces, such as arms, sensors, or the mobile base. The robot property
    is computed lazily to avoid circular dependencies.
    """

    joint_states: list[JointState] = field(default_factory=list)
    """
    Common joint states for the current robot part.
    """

    @classmethod
    @abstractmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        """
        Sets up a default configuration of this robot part in the world, below the given
        robot root.

        This is used to set up a default configuration of the robot part in the world
        after parsing a URDF.
        """

    @abstractmethod
    def setup_hardware_interfaces(self):
        """
        Sets up a default hardware interface for this robot part by setting the
        has_hardware_interface flag to True for relevant connections of this robot part.

        Implement as "pass" if this robot part does not have any hardware interfaces.
        """

    @abstractmethod
    def setup_joint_states(self) -> list[JointState]:
        """
        Sets up default joint states for this robot part.

        Implement as "return []" if this robot part does not have any important joint
        states.
        """

    @synchronized_attribute_modification
    def add_joint_state(self, *, joint_state: JointState) -> None:
        """
        Adds a joint state to this semantic annotation.
        """
        self.joint_states.append(joint_state)
        joint_state.assign_to_robot(robot=self._robot)

    def add_joint_states(self, *, joint_states: list[JointState]) -> None:
        """
        Adds multiple joint states to this semantic annotation.
        """
        for joint_state in joint_states:
            self.add_joint_state(joint_state=joint_state)

    def get_joint_state_by_type(self, *, state_type: JointStateType) -> JointState:
        """
        Returns a JointState for a given joint state type.

        :param state_type: The state type to search for
        :return: The joint state with the given type
        """
        for j in self.joint_states:
            if j.state_type == state_type:
                return j
        raise NoJointStateWithType(joint_state=state_type)

    def has_joint_state_of_type(self, *, state_type: JointStateType) -> bool:
        """
        Whether this part can be commanded into the given joint state.

        :param state_type: The state type to search for
        :return: True if a joint state of that type is defined
        """
        return any(
            joint_state.state_type == state_type for joint_state in self.joint_states
        )

    @classmethod
    def create_with_new_body_in_world(
        cls,
        *,
        name: str,
        world: World,
        world_root_T_self: HomogeneousTransformationMatrix3Dimensional | None = None,
        parent_connection_specification: ConnectionSpecification | None = None,
        scale: Scale | None = None,
    ) -> Self:
        """
        Robot-part bodies originate from the parsed URDF, so they cannot be spawned from
        scratch.

        :raises UselessConceptError: Always, since robot-part bodies must already exist
            in the world.
        """
        raise UselessConceptError(
            reason="The bodies needed for RobotParts should already exist in the world after parsing a URDF"
        )

    @classmethod
    def get_default_root_kinematic_structure_entity_specification(
        cls,
        *,
        name: str | None = None,
        scale: Scale | None = None,
        connection_specification: ConnectionSpecification | None = None,
    ) -> BodySpecification:
        """
        Robot-part geometry comes from the parsed URDF, not from a scale, so a default
        body specification cannot be derived.

        :raises UselessConceptError: Always, since robot-part bodies must already exist
            in the world.
        """
        raise UselessConceptError(
            reason="The bodies needed for RobotParts should already exist in the world after parsing a URDF"
        )

    @property
    def _robot(self) -> AbstractRobot | None:
        """
        :return: The robot this robot part belongs to, or ``None`` if no robot in this
            part's world holds it, or the part is in no world at all.
        :raises DuplicateRobotAssignmentsError: If several robots hold this part.
        """
        if self._world is None:
            return None
        robot_variable = variable(AbstractRobot, self._world.semantic_annotations)
        robot = (
            a(entity(robot_variable))
            .where(contains(robot_variable._robot_parts, self))
            .tolist()
        )
        if len(robot) == 0:
            return None
        if len(robot) > 1:
            raise DuplicateRobotAssignmentsError(robot_part=self, robots=robot)
        return robot[0]

    def _setup_hardware_interfaces_for_active_connections(self):
        """
        Sets up a default hardware interface for the robot part by setting the
        has_hardware_interface flag to True for all active connections of all robot
        parts in this robot part.
        """
        for robot_part in self._robot_parts:
            for connection in robot_part.active_connections:
                self._world.set_dofs_has_hardware_interface(
                    dofs=connection.active_dofs, value=True
                )

    @property
    def active_connections(self) -> list[ActiveConnection]:
        return [
            connection
            for connection in self.connections
            if isinstance(connection, ActiveConnection)
        ]

    def _setup_servos(self) -> None:
        """
        Declare the servos driving this part's joints in a physical simulation (see
        :meth:`_declare_servo`). Does nothing by default: such a part is moved
        kinematically.
        """

    def _declare_servo(
        self, *, connection: ActiveConnection1DOF, servo: JointServo
    ) -> None:
        """
        Drive one of this part's joints with a position servo in a physical simulation:
        the servo's gains become a
        :class:`~semantic_digital_twin.world_description.world_entity.PositionServo`
        actuator on the joint's degree of freedom, its dynamics, if it states any, the
        joint's own.

        A joint that follows another joint's degree of freedom, such as a gripper's
        mimic joints, gets the dynamics but no actuator of its own: the servo already
        driving that degree of freedom drives it too.

        :param connection: The joint to drive.
        :param servo: What drives it.
        """
        if servo.dynamics is not None:
            connection.dynamics = servo.dynamics
        self._add_servo(
            servo=PositionServo(
                name=PrefixedName(
                    name=f"{connection.raw_dof.name.name}_servo",
                    prefix=connection.raw_dof.name.prefix,
                ),
                gains=servo.gains,
            ),
            degree_of_freedom=connection.raw_dof,
        )

    def _add_servo(
        self, *, servo: Actuator, degree_of_freedom: DegreeOfFreedom
    ) -> None:
        """
        Drive a degree of freedom with a servo in a physical simulation, unless a servo
        drives it already.

        :param servo: The servo, not yet driving anything.
        :param degree_of_freedom: The degree of freedom to drive.
        """
        if any(
            degree_of_freedom in actuator.dofs for actuator in self._world.actuators
        ):
            return
        servo.add_dof(dof=degree_of_freedom)
        self._world.add_actuator(actuator=servo)

    def _compensate_gravity(self) -> None:
        """
        Let a physical simulation carry the weight of this part's bodies, as a servoed
        part holds its own weight.
        """
        for body in self.bodies:
            compensation = body.get_simulator_property_of_type(
                property_type=GravityCompensation
            )
            if compensation is None:
                body.add_simulator_property(
                    simulator_property=GravityCompensation(fraction=1.0)
                )
                continue
            compensation.fraction = 1.0


@dataclass(eq=False, kw_only=True)
class ServoedRobotPart(AbstractRobotPart, ABC):
    """
    A robot part whose joints are each driven by a :class:`JointDrive` in a physical
    simulation.
    """

    @property
    @abstractmethod
    def drive_of_each_joint(self) -> dict[str, JointDrive]:
        """
        What drives each joint of this part, by the joint's name.
        """

    @classproperty
    def holds_its_own_weight(cls) -> bool:
        """
        Whether a physical simulation carries the weight of this part's bodies, see
        :meth:`_compensate_gravity`.
        """
        return False

    def _setup_servos(self) -> None:
        """
        Like :meth:`AbstractRobotPart._setup_servos`, but declares the servo of every joint
        in :attr:`drive_of_each_joint`, and compensates gravity when the part
        :attr:`holds_its_own_weight`.
        """
        for joint_name, drive in self.drive_of_each_joint.items():
            connection = self._world.get_connection_by_name(name=joint_name)
            self._declare_servo(
                connection=connection, servo=drive.servo_for(connection=connection)
            )
        if self.holds_its_own_weight:
            self._compensate_gravity()


@dataclass(eq=False, kw_only=True)
class GripsWithASetForce(ServoedRobotPart, ABC):
    """
    A gripper whose driver moves the fingers at a set speed until they touch what they
    grasp and then presses each of them against it with a set force, both of which each
    grasp may choose.
    """

    @classproperty
    @abstractmethod
    def default_finger_velocity(cls) -> float:
        """
        The speed each finger moves at when a motion asks for none, in m/s.
        """

    @classproperty
    @abstractmethod
    def maximum_grasp_force(cls) -> float:
        """
        The largest force the driver presses a finger with, in newtons.
        """

    @classproperty
    @abstractmethod
    def default_grasp_force(cls) -> float:
        """
        The force a finger presses with when a grasp asks for none, in newtons.
        """

    def press_with(self, *, grasp_force: float) -> None:
        """
        Let the servos of the fingers press each finger with `grasp_force`: a servo
        driving several fingers through one degree of freedom pushes as hard as all.

        :raises GraspForceBeyondGripper: If `grasp_force` is not within (0,
            :attr:`maximum_grasp_force`].
        """
        if not 0.0 < grasp_force <= self.maximum_grasp_force:
            raise GraspForceBeyondGripper(gripper=self, grasp_force=grasp_force)
        finger_dofs = {
            self._world.get_connection_by_name(name=joint_name).raw_dof
            for joint_name in self.drive_of_each_joint
        }
        for servo in self._world.actuators:
            if not isinstance(servo, PositionServo):
                continue
            [dof] = servo.dofs
            if dof not in finger_dofs:
                continue
            fingers = [
                connection
                for connection in self._world.connections
                if isinstance(connection, ActiveConnection1DOF)
                and connection.raw_dof is dof
            ]
            servo.gains = replace(servo.gains, torque_limit=grasp_force * len(fingers))


@dataclass(eq=False, kw_only=True)
class HasGripperActionServers(AbstractRobotPart, ABC):
    """
    A gripper whose real hardware moves through ROS actions its driver serves, rather
    than through commands for its joints.
    """

    @abstractmethod
    def action_topic_serving(self, *, state_type: JointStateType | None) -> str | None:
        """
        :param state_type: The state to bring the gripper into.
        :return: The name the driver serves the action bringing the gripper into
            `state_type` under, None if it serves none for that state.
        """


@dataclass(eq=False, kw_only=True)
class RobotKinematicChain(
    AbstractRobotPart, HasInputSource[JointPositionSource], KinematicChain, ABC
):
    """
    A robot part that consists of the chain of bodies and connections from its root body
    to its tip body, so it can stand wherever a :class:`KinematicChain` is taken.
    """

    tip: Body = field(kw_only=True)
    """
    The body at the end of the kinematic chain.
    """

    source: TGenericInputSource = field(
        default_factory=SimulatedJointPositionSource, kw_only=True
    )
    """
    Where the positions of this chain's joints come from.
    """

    @classproperty
    def topic_name(cls) -> str:
        """
        The topic a robot publishes the positions of its joints on.
        """
        return RobotTopic.JOINT_STATES

    @classmethod
    def simulated_source(cls) -> JointPositionSource:
        return SimulatedJointPositionSource()

    def real_source(self, *, node: Node) -> JointPositionSource:
        from semantic_digital_twin.adapters.ros.input_synchronization import (
            PendingJointPositionSource,
        )

        return PendingJointPositionSource(
            world=self._world,
            node=node,
            topic_name=self.topic_name,
            connections=self.active_connections,
        )

    def _kinematic_structure_entities(
        self, *, visited: set[int]
    ) -> list[KinematicStructureEntity]:
        """
        Computes the kinematic structure entities of this kinematic chain, which are the
        bodies and connections that make up the kinematic chain, including the bodies of
        any robot parts that are part of this kinematic chain.
        """
        if id(self) in visited:
            return []
        visited.add(id(self))
        kinematic_structure_entities = [
            entity
            for entity in self._world.compute_chain_of_kinematic_structure_entities(
                root=self.root, tip=self.tip
            )
        ]

        for robot_part in self._robot_parts:
            kinematic_structure_entities.extend(
                robot_part._kinematic_structure_entities(visited=visited)
            )

        return kinematic_structure_entities

    @property
    def connections(self) -> list[Connection]:
        """
        Returns the connections of the kinematic chain.

        This is a list of connections between the bodies in the kinematic chain
        """
        if self.root == self.tip:
            return []
        return self._world.compute_chain_of_connections(root=self.root, tip=self.tip)

    def approximate_length(self) -> float:
        """
        Approximates the length of the kinematic chain by adding up  the distance
        between each body pair along the chain. For a :class:`ScrewAxisConnection` that
        :attr:`~ScrewAxisConnection.behaves_like_a_prismatic_connection`, the upper
        limit of the connection is used, so the function returns the maximum length.

        :return: the approximate length of the kinematic chain
        """
        length = 0
        for connection in self.connections:
            parent_pose = connection.parent.global_pose
            child_pose = connection.child.global_pose
            dist = (
                connection.dof.limits.upper.position
                if (
                    isinstance(connection, ScrewAxisConnection)
                    and connection.behaves_like_a_prismatic_connection
                )
                else parent_pose.position.euclidean_distance(other=child_pose.position)
            )
            length += dist
        return length


@dataclass(eq=False, kw_only=True)
class Sensor(HasRootBody, ABC):
    """
    A sensor rooted at the body from which it perceives the environment.
    """


# %% Camera projection types
TCameraModel = TypeVar("TCameraModel", bound=CameraModel)
"""
Projection model accepted by a camera.
"""


@dataclass(eq=False, kw_only=True)
class Camera(Sensor, Generic[TCameraModel], SubClassSafeGeneric):
    """
    An image sensor rooted at its optical frame.

    The root axes are positive x right, positive y down, and positive z into the scene.
    Its mounting pose belongs to the world connection of the root body.
    """

    camera_model: TCameraModel = field(kw_only=True)
    """
    Native projection model of the camera.
    """

    camera_range: CameraRange = field(default_factory=CameraRange, kw_only=True)
    """
    Usable distance interval of the camera.
    """

    modalities: tuple[CameraModality, ...] = field(default_factory=tuple, kw_only=True)
    """
    Kinds of image data the camera can produce.
    """

    @property
    def field_of_view(self) -> FieldOfView:
        """
        Return the angular extent of the native camera model.
        """
        return self.camera_model.field_of_view

    @property
    def resolution(self) -> CameraResolution:
        """
        Return the native image resolution.
        """
        return self.camera_model.resolution

    @property
    def viewing_direction(self) -> Vector3Dimensional:
        """
        Return optical positive z expressed in the camera root.

        :return: Forward direction with the optical root as its reference frame.
        """
        return Vector3Dimensional.Z(reference_frame=self.root)

    @classproperty
    def optical_R_forward_view(
        cls: type[Camera],
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Express the x-forward viewing frame in right-down-forward optical axes.

        :return: Rotation from the forward-view frame into optical axes.
        """
        return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            pitch=-np.pi / 2
        )

    @property
    def world_T_forward_view(self) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Return the world-space x-forward pose with the optical image orientation.

        :return: Forward-view pose preserving the optical root orientation.
        """
        return self.root.global_transform @ self.optical_R_forward_view


TCamera = TypeVar("TCamera", bound=Camera)
"""
A kind of camera.
"""


@dataclass(eq=False, kw_only=True)
class RobotCamera(Camera[TCameraModel], AbstractRobotPart, Generic[TCameraModel], ABC):
    """
    An optical-frame-rooted camera that participates in robot-part lifecycle handling.
    """

    default_camera: bool = False
    """
    Whether this camera is the robot's default camera.
    """

    minimal_height: float = 0.0
    """
    Minimal camera height above the ground in meters.
    """

    maximal_height: float = 1.0
    """
    Maximal camera height above the ground in meters.
    """

    @staticmethod
    def create_optical_body(
        *,
        mounting_body: Body,
        parent_T_optical: HomogeneousTransformationMatrix3Dimensional,
    ) -> Body:
        """
        Add a geometry-free optical body when the robot description lacks an optical frame.

        Use the returned body as the camera root. If the description already provides
        an optical frame, use that body directly as the camera root instead.

        :param mounting_body: Mounting body in the robot world.
        :param parent_T_optical: Optical pose relative to the mounting body.
        :return: Optical body attached by a fixed connection.
        """
        optical_root = Body(
            name=PrefixedName(
                name=f"{mounting_body.name.name}_camera_optical_frame",
                prefix=mounting_body.name.prefix,
            )
        )
        with mounting_body._world.modify_world():
            mounting_body._world.add_connection(
                connection=FixedConnection(
                    parent=mounting_body,
                    child=optical_root,
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional(
                        data=parent_T_optical,
                        reference_frame=mounting_body,
                        child_frame=optical_root,
                    ),
                )
            )
        return optical_root


@dataclass(eq=False, kw_only=True)
class Finger(RobotKinematicChain, ABC):
    """
    A finger is a kinematic chain attached to a gripper to manipulate objects.
    """

    finger_tip_frame: Body | None = None
    """
    The frame of the finger tip.

    Could be used to align the finger with, for example, a button.
    """


@dataclass(eq=False, kw_only=True)
class EndEffector(AbstractRobotPart, ABC):
    """
    Abstract base class of robot end effector.

    Always has a tool frame.
    """

    tool_frame: Body = field(kw_only=True)
    """
    The tool frame or tool center point of the end_effector.

    Usually the point the robot tries to align with the object.
    """

    def default_configuration(
        self,
        *,
        state_type: GripperState,
        finger_velocity: float | None = None,
        grasp_force: float | None = None,
    ) -> GripperConfiguration:
        """
        Build the default gripper configuration for a state this end effector declares.

        :param state_type: The state type to build the configuration for.
        :param finger_velocity: Optional maximum finger joint velocity (in m/s) to
            enforce during the motion.
        :param grasp_force: See :attr:`GripperConfiguration.grasp_force`.
        :return: The configuration carrying the declared joint state for that type.
        """
        configuration = GripperStateConfiguration.from_state_type(
            end_effector=self, state_type=state_type
        )
        if finger_velocity is not None:
            configuration.finger_velocity = finger_velocity
        configuration.grasp_force = grasp_force
        return configuration

    def __post_init__(self) -> None:
        """
        :raises GripperAxesNotPerpendicular: If :attr:`approach_axis` and
            :attr:`closing_axis` are not perpendicular.
        """
        super().__post_init__()
        approach = self.approach_axis.to_np()[:3]
        closing = self.closing_axis.to_np()[:3]
        if not np.isclose(float(approach @ closing), 0.0, atol=1e-6):
            raise GripperAxesNotPerpendicular(end_effector=self)

    @property
    @abstractmethod
    def approach_axis(self) -> Vector3Dimensional:
        """
        The direction the gripper travels toward an object, expressed in
        :attr:`tool_frame`.

        It is the x-axis of the grasp frame
        :meth:`~semantic_digital_twin.semantic_annotations.mixins.IsGraspable.grasp_candidates`
        describes.
        """

    @property
    @abstractmethod
    def closing_axis(self) -> Vector3Dimensional:
        """
        The axis the fingers close along, expressed in :attr:`tool_frame`.

        It is the y-axis of the grasp frame
        :meth:`~semantic_digital_twin.semantic_annotations.mixins.IsGraspable.grasp_candidates`
        describes, and has to be perpendicular to :attr:`approach_axis`.
        """

    @property
    def tool_R_grasp(self) -> RotationMatrix:
        """
        The grasp frame's orientation in :attr:`tool_frame`, spanned by
        :attr:`approach_axis` and :attr:`closing_axis`.
        """
        return RotationMatrix.from_vectors(
            x=self.approach_axis,
            y=self.closing_axis,
            reference_frame=self.tool_frame,
        )

    def tool_frame_goal(self, *, grasp_pose: Pose3Dimensional) -> Pose3Dimensional:
        """
        Express a grasp frame as a goal for this end effector's tool frame.

        Grippers differ in which way their tool frame points, so a grasp frame only
        becomes a tool frame goal once the end effector's own orientation is applied.

        :param grasp_pose: The grasp frame to reach.
        :return: The pose the tool frame has to reach, in ``grasp_pose``'s frame.
        """
        grasp_R_tool = self.tool_R_grasp.inverse()
        return Pose3Dimensional(
            position=grasp_pose.position,
            orientation=(
                grasp_pose.rotation_matrix.to_coordinate_change() @ grasp_R_tool
            ).quaternion,
            reference_frame=grasp_pose.reference_frame,
        )

    def tool_frame_goal_for_point(
        self, *, tool_P_point: Point3Dimensional, grasp_pose: Pose3Dimensional
    ) -> Pose3Dimensional:
        """
        Express a grasp frame as the goal that puts a point of this gripper on it, where
        :meth:`tool_frame_goal` puts the tool frame itself there.

        :param tool_P_point: The point to put on the grasp, read in the tool frame.
        :param grasp_pose: The grasp frame to reach.
        :return: The pose the tool frame has to reach, in ``grasp_pose``'s frame.
        """
        oriented = self.tool_frame_goal(grasp_pose=grasp_pose)
        return Pose3Dimensional(
            position=grasp_pose.position
            - oriented.rotation_matrix.to_coordinate_change() @ tool_P_point.vector3,
            orientation=oriented.quaternion,
            reference_frame=grasp_pose.reference_frame,
        )

    @property
    def held_body(self) -> Body | None:
        """
        The body hanging off the tool frame.

        :raises MoreThanOneBodyHeld: If the tool frame has more than one child, since
            there is then no single body the gripper holds.
        :return: The held body, or ``None`` when the gripper holds nothing.
        """
        children = self.tool_frame.child_kinematic_structure_entities
        if not children:
            return None
        if len(children) > 1:
            raise MoreThanOneBodyHeld(end_effector=self, held_bodies=children)
        return children[0]

    def held_body_T_grasp_at(
        self, *, tool_P_point: Point3Dimensional
    ) -> Pose3Dimensional:
        """
        The grasp this gripper has on the body it holds, read off the transform between
        the tool frame and that body, with the grasp sitting at a given point of the
        gripper rather than at the tool frame.

        :param tool_P_point: The point the grasp sits at, read in the tool frame.
        :return: The grasp frame, in :attr:`held_body`'s frame.
        :raises NothingHeld: If the gripper holds nothing.
        """
        body = self.held_body
        if body is None:
            raise NothingHeld(end_effector=self)
        return self.body_T_grasp(body=body, tool_P_grasp=tool_P_point)

    def body_T_grasp(
        self, *, body: Body, tool_P_grasp: Point3Dimensional
    ) -> Pose3Dimensional:
        """
        The grasp this gripper has on `body` as both stand now, whether or not `body`
        hangs off the tool frame.

        :param body: The body the grasp is on.
        :param tool_P_grasp: The point of the gripper the grasp sits at.
        :return: The grasp frame, in the frame of `body`.
        """
        body_T_tool = self._world.transform(
            spatial_object=self.tool_frame.global_transform, target_frame=body
        )
        return HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
            point=body_T_tool @ tool_P_grasp,
            rotation_matrix=body_T_tool.rotation @ self.tool_R_grasp,
            reference_frame=body,
        ).pose

    @property
    def held_bodies(self) -> list[Body]:
        """
        :return: The bodies with collision attached below the tool frame, where a grasped
            object hangs after a pick-up.
        """
        return [
            entity
            for entity in self._world.get_kinematic_structure_entities_of_branch(
                root=self.tool_frame
            )
            if entity != self.tool_frame
            and isinstance(entity, Body)
            and entity.has_collision()
        ]


@dataclass(eq=False, kw_only=True)
class Torso(RobotKinematicChain, ABC):
    """
    The torso of a robot, which is a kinematic chain providing additional shared degrees
    of freedom to its attachments, such as arms or the neck.
    """


@dataclass(eq=False, kw_only=True)
class Arm(RobotKinematicChain, HasEndEffector[TGenericEndEffector], ABC):
    """
    An arm is a kinematic chain that has an end effector attached to it.
    """


@dataclass(eq=False, kw_only=True)
class Neck(
    RobotKinematicChain,
    HasSensors[Unpack[TGenericSensors]],
    ABC,
):
    """
    The neck of a robot, which is a kinematic chain that has a camera attached to it.
    """


TGenericDrive = TypeVar("TGenericDrive", bound=WheeledDrive)


@dataclass(eq=False, kw_only=True)
class MountingTable(Table, AbstractRobotPart, ABC):
    """
    The table a stationary robot is bolted onto: the robot's base and, at the same
    time, a table objects can stand on, with everything the :class:`Table` annotation
    offers such as its supporting surface.
    """

    def setup_hardware_interfaces(self):
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls(root=robot_root)


@dataclass(eq=False, kw_only=True)
class MobileBase(
    AbstractRobotPart, Generic[TGenericDrive], HasInputSource[BasePoseSource], ABC
):
    """
    The base of a robot.

    The drive connection attaching the base to its ``odom`` frame is bound as the
    generic parameter (e.g. ``MobileBase[OmniDrive]``) by each concrete mobile base.
    """

    full_body_controlled: bool = field(default=False, kw_only=True)
    """
    If True, the robot can move its entire body during a motion.

    If False, only the robot will always stand still when moving an arm.
    """

    source: TGenericInputSource = field(
        default_factory=SimulatedBasePoseSource, kw_only=True
    )
    """
    Where the pose of this base comes from.
    """

    @classmethod
    def simulated_source(cls) -> BasePoseSource:
        return SimulatedBasePoseSource()

    def real_source(self, *, node: Node) -> BasePoseSource:
        """
        :raises MissingDriveConnectionError: If there is no drive the odometry could be
            written into.
        """
        from semantic_digital_twin.adapters.ros.input_synchronization import (
            SubscribedBasePoseSource,
        )

        return SubscribedBasePoseSource(
            world=self._world,
            node=node,
            topic_name=self.topic_name,
            connection=self.drive,
        )

    @property
    def drive(self) -> WheeledDrive:
        """
        The drive attaching the root of this base's robot to its parent.

        :raises MissingDriveConnectionError: If this base belongs to no robot, or its
            robot is not attached by a drive.
        """
        robot = self._robot
        if robot is None or robot.drive is None:
            raise MissingDriveConnectionError(robot_part=self)
        return robot.drive

    @classproperty
    @abstractmethod
    def forward_axis(cls) -> Vector3Dimensional:
        """
        The axis of this base that points where the robot faces.
        """

    @property
    def drive_servos(self) -> DriveServos | None:
        """
        The servos moving this base across the floor in a physical simulation, or
        ``None`` if the base is moved kinematically there.
        """
        return None

    @classproperty
    def odometry_body_name(cls) -> str:
        """
        The name of the frame the real robot reports the odometry of this base relative
        to.
        """
        return "odom"

    @classproperty
    def drive_velocity_limits(cls) -> DriveVelocityLimits:
        """
        How fast the drive of the real robot may move this base.
        """
        return DriveVelocityLimits(translation=0.2, rotation=0.2)

    @classmethod
    def create_drive(
        cls,
        *,
        world: World,
        parent: KinematicStructureEntity,
        child: KinematicStructureEntity,
    ) -> TGenericDrive:
        """
        Create the drive this base declares, limited to :attr:`drive_velocity_limits`.

        :param world: The world the drive's degrees of freedom are added to.
        :param parent: The body the base drives relative to.
        :param child: The root of the base's robot.
        :return: The created drive.
        """
        limits = cls.drive_velocity_limits
        return cls.get_drive_connection_type().create_with_dofs(
            world=world,
            parent=parent,
            child=child,
            translation_velocity_limits=limits.translation,
            rotation_velocity_limits=limits.rotation,
        )

    def _setup_servos(self) -> None:
        """
        Like :meth:`AbstractRobotPart._setup_servos`, but declares the servos of the drive
        attaching this base's robot to its ``odom``, if the robot has one.
        """
        drive = self._robot.drive
        if drive is None:
            return
        self.declare_drive_servos(drive=drive)

    def declare_drive_servos(self, *, drive: WheeledDrive) -> None:
        """
        Drive every degree of freedom the drive attaching this base to its ``odom`` is
        commanded with, such as its translational velocities and its yaw, with the
        velocity servos of :attr:`drive_servos`, if it has any.

        :param drive: The drive attaching this base's robot to its ``odom``.
        """
        drive_servos = self.drive_servos
        if drive_servos is None:
            return
        for degree_of_freedom in drive.active_dofs:
            self._add_servo(
                servo=VelocityServo(
                    name=PrefixedName(
                        name=f"{drive.name.name}_{degree_of_freedom.name.name}_servo",
                        prefix=degree_of_freedom.name.prefix,
                    ),
                    gains=(
                        drive_servos.rotation_gains
                        if degree_of_freedom == drive.yaw
                        else drive_servos.translation_gains
                    ),
                ),
                degree_of_freedom=degree_of_freedom,
            )

    @property
    def base_R_front(self) -> RotationMatrix:
        """
        The rotation from this base's own axes to the frame whose x-axis is its front.

        A heading says where the front should point as its x-axis, so this is what turns
        one into a base pose and, inverted the other way, reads one back off a base pose.
        """
        return RotationMatrix.from_vectors(
            x=self.forward_axis, z=Vector3Dimensional.Z()
        )

    def pose_facing(
        self, *, heading: Pose3Dimensional | Pose2Dimensional
    ) -> Pose3Dimensional:
        """
        The base pose whose :attr:`forward_axis` points along ``heading``.

        ``heading``'s orientation says where the robot's front should point, written as
        its x-axis, so the same heading serves bases modelled with different axes. Its
        position is kept as it is.
        """
        heading_3_dimensional = (
            heading.pose if isinstance(heading, Pose2Dimensional) else heading
        )
        reference_T_heading = heading_3_dimensional.to_coordinate_change()
        return HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
            point=reference_T_heading.position,
            rotation_matrix=reference_T_heading.rotation @ self.base_R_front.inverse(),
            reference_frame=heading.reference_frame,
        ).pose

    @classmethod
    def get_drive_connection_type(cls) -> type[TGenericDrive]:
        """
        The connection type attaching this mobile base to its ``odom`` frame.

        Resolved from the generic drive parameter bound by the concrete mobile base.
        """
        return get_generic_type_parameters(cls, MobileBase)[0]

    @property
    def bounding_box(self) -> VolumetricBoundingBox:
        """
        The bounding box of the base's root body's collision, in the world's root frame.
        """
        return self.root.collision.bounding_box_collection_in_frame(
            reference_frame=self._world.root
        ).bounding_box()

    @property
    def base_radius(self) -> float:
        """
        Approximates the radius of the mobile base, as the average between the radius in the x and y axis.

        :return: The approximate radius of the mobile base, in meters.
        """
        return (self.bounding_box.depth / 2 + self.bounding_box.width / 2) / 2


@dataclass(eq=False, kw_only=True)
class AbstractRobot(Agent, HasRobotParts, ABC):
    """
    This implementation was initially introduced in https://github.com/cram2/cognitive_robot_abstract_machine/pull/290
    To see a more detailed account of the reasoning, refer to that PRs description.

    ---------------------------------------------------------------------------------------------

    Specification of an abstract robot and its semantic annotations.

    This class serves as the foundation for robot handling within the framework,
    designed to ensure consistency and expressiveness in robot definitions.

    Design Evolution and Rationale
    ------------------------------
    Before settling on the current architecture, two primary approaches were
    considered for representing diverse robot structures:

    1.  **Unified Base Class**: Providing every robot part with all possible
        fields (e.g., arms, torso, mobile base) regardless of actual hardware.
        This was rejected because it led to redundant data, confusing APIs where
        most fields remained ``None``, and a significant maintenance burden to
        keep duplicated information synchronized.
    2.  **Specialized Structures (Chosen)**: Defining only the fields relevant
        to a specific robot part (e.g., ``Tracy.arms``, but
        ``PR2.mobile_base.torso.arms``). This approach was chosen because it
        accurately describes any robot structure without duplication.

    To overcome the lack of deep type-hinting in specialized structures, the
    framework utilizes Python Generics and the ``SubclassSafeGeneric`` pattern.
    While this involves more "under-the-hood" complexity, it was judged
    superior to alternatives like ``typing.Annotated`` or manual field
    overrides, which require excessive boilerplate and increase the risk of
    developer error.

    Implementation and Automation
    -----------------------------
    To reduce the learning curve and prevent invalid world states, several
    critical processes are automated:

    *   **Synchronization**: The framework automatically handles the order in
        which semantic annotations are added to the world, removing the need
        for developers to understand complex internal synchronization
        requirements.
    *   **Initialization**: Sub-parts are automatically instantiated based on
        generic type hints, ensuring that robot structures are valid by
        construction.

    Rules for Implementing a New Robot
    ----------------------------------
    When implementing a new robot, follow these three rules:

    1.  **Map Concepts**: Create a new class for every distinct part of the
        robot defined in ``robot_parts.py``.
    2.  **Define Hierarchy**: Use mixins and generics to define direct
        parent-child relationships (e.g.,
        ``PR2RightArm(HasEndEffector[PR2RightGripper])``).
    3.  **Implement Abstract Methods**: Fill in the required abstract methods.
        If a method does not apply (e.g., no hardware interface), a simple
        ``pass`` is sufficient.

    Validation
    ----------
    Call the ``validate()`` method to confirm that all fields are plausibly
    filled and that the robot can be synchronized without issues.
    """

    @property
    def is_in_collision(self) -> bool:
        """
        :return: Whether any body of this robot is below the violated distance the
            active collision rules set for it.
        """
        own_bodies = set(self.bodies_with_collision)
        collision_manager = self._world.collision_manager
        return any(
            contact.distance
            < collision_manager.get_violated_distance(
                body_a=contact.body_a, body_b=contact.body_b
            )
            for contact in collision_manager.compute_collisions().contacts
            if contact.body_a in own_bodies or contact.body_b in own_bodies
        )

    @property
    def is_within_an_external_buffer_zone(self) -> bool:
        """
        :return: Whether any body of this robot is closer to a body outside it than the
            buffer-zone distance the active collision rules keep between the two.
        """
        own_bodies = set(self.bodies_with_collision)
        collision_manager = self._world.collision_manager
        return any(
            contact.distance
            < collision_manager.get_buffer_zone_distance(
                body_a=contact.body_a, body_b=contact.body_b
            )
            for contact in collision_manager.compute_collisions().contacts
            if (contact.body_a in own_bodies) != (contact.body_b in own_bodies)
        )

    @classmethod
    @abstractmethod
    def get_ros_file_path(cls) -> str:
        """
        Returns a ROS file path pointing to the description of this robot, for example a
        URDF file.
        """

    @classmethod
    def is_description_installed(cls) -> bool:
        """
        :return: Whether the file :meth:`get_ros_file_path` points to is on this
            machine.
        """
        try:
            return os.path.isfile(
                CompositePathResolver().resolve(uri=cls.get_ros_file_path())
            )
        except PathResolutionError:
            return False

    @classproperty
    def uses_visual_as_collision_backup(cls) -> bool:
        """
        :return: Whether links of this robot's description that carry no collision
            geometry collide with their visual geometry instead.

        Override where the description leaves cosmetic parts, such as covers, drawn but
        not described for contact, which otherwise leaves them invisible to collision
        checking even though they bound the robot's real shape.
        """
        return False

    @classproperty
    def collision_srdf_file(cls) -> Path | None:
        """
        :return: The SRDF file holding the collision configuration of this robot, such
            as its self-collision matrix and the collision spheres its links are given
            when it is created, or None if none is saved for it.
        """
        return None

    def _setup_collision_spheres(self) -> None:
        """
        Give the links of this robot the collision spheres its
        :attr:`collision_srdf_file` saves for them.
        """
        if self.collision_srdf_file is None:
            return
        CollisionSRDF(srdf_file=self.collision_srdf_file).load_collision_spheres(
            bodies=self.bodies
        )

    @classmethod
    def from_description(cls) -> Self:
        """
        :return: This robot, in a world holding nothing but it, read from its own
            description: the URDF :meth:`get_ros_file_path` points to, unless the robot
            is described in another format.
        :raises RobotDescriptionMissingError: If this robot declares no description
            file.
        """
        description_file_path = cls.get_ros_file_path()
        if not description_file_path:
            raise RobotDescriptionMissingError(robot_class=cls)
        return cls.from_world(
            world=URDFParser.from_file(
                file_path=description_file_path,
                use_visual_as_collision_backup=cls.uses_visual_as_collision_backup,
            ).create_world()
        )

    @classmethod
    @abstractmethod
    def _get_root_body_name(cls) -> str:
        """
        Returns the name of the root body of the robot in the world, which serves as the
        entry point for traversing the robot's kinematic structure.
        """

    def setup_robot_part_semantic_annotations(self) -> None:
        """
        Sets up the semantic annotations for all robot parts of this robot.
        """
        super().setup_robot_part_semantic_annotations()

    @classmethod
    def from_world(cls, *, world: World) -> Self:
        """
        Creates a robot from a world.
        """
        return cls.from_branch_in_world(branch_root=world.root)

    @classmethod
    def from_branch_in_world(cls, *, branch_root: KinematicStructureEntity) -> Self:
        """
        Creates a robot from a branch in a world.

        This is useful when you have multiple of the same robots in the same world,
        which would normally cause naming conflicts.
        """
        world = branch_root._world
        robot_root = world.get_body_in_branch_by_name(
            branch_root=branch_root, name=cls._get_root_body_name()
        )
        with world.modify_world():
            self = cls(
                root=robot_root,
            )
            self.setup_robot_part_semantic_annotations()
            world.add_semantic_annotation_recursively(semantic_annotation=self)
            for robot_part in self._robot_parts:
                robot_part.setup_hardware_interfaces()
                robot_part.add_joint_states(
                    joint_states=robot_part.setup_joint_states()
                )
                robot_part._setup_servos()
            self._setup_collision_spheres()
            self._setup_collision_rules()
            self._setup_velocity_limits()
            return self

    @property
    def controlled_connections(self) -> list[ActiveConnection]:
        """
        A subset of the robot's connections that are controlled by a controller.
        """
        return [
            connection
            for connection in self.connections
            if isinstance(connection, ActiveConnection) and connection.is_controlled
        ]

    @property
    def degrees_of_freedom_with_hardware_interface(self) -> list[DegreeOfFreedom]:
        """
        The number of degrees of freedom of the robot, which is the sum of the degrees
        of freedom of all its end_effectors.
        """
        dofs_with_hardware_interfaces = []
        for connection in self.connections:
            dofs = connection.controlled_dofs
            for dof in dofs:
                if dof in dofs_with_hardware_interfaces:
                    continue
                dofs_with_hardware_interfaces.append(dof)
        return dofs_with_hardware_interfaces

    def validate(self) -> bool:
        """
        Validate world identity, camera defaults, part ownership, and mixin constraints.

        Robots without declared cameras need no default camera.

        :return: Whether every robot annotation constraint holds.
        :raises CopiedWorldDiffersFromOriginalError: If deepcopying the world does not
            reproduce the original world's entities.
        :raises MissingDefaultCameraError: If the robot declares cameras but marks none
            of them as its default camera.
        :raises RobotPartBelongsToAnotherRobotError: If a robot part refers to a robot
            other than this one.
        """
        self_world_copy = deepcopy(self._world)

        differing_entity_hashes = set(
            self_world_copy._world_entity_hash_table.keys()
        ) ^ set(self._world._world_entity_hash_table.keys())
        if differing_entity_hashes:
            raise CopiedWorldDiffersFromOriginalError(
                world=self._world,
                differing_entity_hashes=sorted(differing_entity_hashes),
            )

        declared_cameras = [
            part for part in self._robot_parts if isinstance(part, Camera)
        ]
        if declared_cameras and self.get_default_camera() is None:
            raise MissingDefaultCameraError(robot=type(self))

        for part in self._robot_parts:
            if part._robot != self:
                raise RobotPartBelongsToAnotherRobotError(robot_part=part, robot=self)

            if isinstance(part, RobotPartMixin):
                part.validate()

        return True

    def _setup_velocity_limits(self) -> None:
        """
        Sets up velocity limits for 1-DOF connections in the robot.
        """
        vel_limits = defaultdict(
            lambda: 1.0,
        )
        self.tighten_dof_velocity_limits_proportionally(maximum_velocity=1)

    @property
    def drive(self) -> WheeledDrive | None:
        """
        The connection which the robot uses for driving.
        """
        parent_connection = self.root.parent_connection
        if isinstance(parent_connection, WheeledDrive):
            return parent_connection
        return None

    def set_root_pose(self, *, pose: Pose3Dimensional) -> None:
        """
        Place the robot's root at ``pose``.

        A pose that is not already expressed in the root connection's parent frame is
        converted into it, so the robot lands at ``pose`` no matter how many frames (an
        ``odom``, for example) sit between that frame and the pose's own.

        ..note:: A drive that cannot represent every degree of freedom applies only what
            it can, so the root reaches ``pose`` only within the drive's own limits.

        :param pose: The pose the robot's root should end up at.
        """
        connection = self.root.parent_connection
        parent_kinematic_structure_entity = connection.parent
        if pose.reference_frame is not parent_kinematic_structure_entity:
            pose = self._world.transform(
                spatial_object=pose, target_frame=parent_kinematic_structure_entity
            )

        connection.origin = pose.to_coordinate_change()

    @property
    def _one_dof_connections(self) -> list[ActiveConnection1DOF]:
        """
        All 1-DOF active connections that belong to this robot.

        Velocity limit adjustments must only touch the robot's own joints, never
        unrelated environment joints (drawers, doors, ...) in the same world.
        """
        return [
            connection
            for connection in self.connections
            if isinstance(connection, ActiveConnection1DOF)
        ]

    def tighten_dof_velocity_limits_of_1dof_connections(
        self,
        *,
        new_limits: defaultdict[ActiveConnection1DOF, float],
    ) -> None:
        """
        Convenience method for tightening the velocity limits of all one degree-of-
        freedom (1DOF) active connections in the system.

        The method iterates through all connections of type `ActiveConnection1DOF` and
        configures their velocity limits by overwriting the existing lower and upper
        limit values with the provided ones.

        :param new_limits: A dictionary linking 1DOF connections to their corresponding
            new velocity limits. The keys are of type `ActiveConnection1DOF`, and the
            values represent the new velocity limits specific to each connection.
        """
        for connection in self._one_dof_connections:
            connection.raw_dof._overwrite_dof_limits(
                new_lower_limits=DerivativeMap(
                    position=None,
                    velocity=-new_limits[connection],
                    acceleration=None,
                    jerk=None,
                ),
                new_upper_limits=DerivativeMap(
                    position=None,
                    velocity=new_limits[connection],
                    acceleration=None,
                    jerk=None,
                ),
            )

    def tighten_dof_velocity_limits_proportionally(
        self, *, maximum_velocity: float
    ) -> None:
        """
        Tightens the velocity limits of all 1-DOF active connections proportionally,
        preserving the relative magnitudes defined in the original robot description.

        The joint with the highest current velocity limit is mapped to
        ``maximum_velocity``; all others are scaled by the same factor.
        Joints with no velocity limit are left unchanged.

        If the current maximum is already at or below ``maximum_velocity``,
        no changes are applied.

        :param maximum_velocity: The target velocity for the joint with the
            highest current velocity limit.
        """
        connections_with_velocity_limits = [
            (connection, connection.raw_dof.limits.upper.velocity)
            for connection in self._one_dof_connections
            if connection.raw_dof.limits.upper.velocity is not None
        ]
        if not connections_with_velocity_limits:
            return
        original_maximum = max(
            velocity for _, velocity in connections_with_velocity_limits
        )
        if original_maximum <= maximum_velocity:
            return
        scale_factor = maximum_velocity / original_maximum
        for connection, current_velocity in connections_with_velocity_limits:
            scaled_limit = current_velocity * scale_factor
            connection.raw_dof._overwrite_dof_limits(
                new_lower_limits=DerivativeMap(
                    position=None, velocity=-scaled_limit, acceleration=None, jerk=None
                ),
                new_upper_limits=DerivativeMap(
                    position=None, velocity=scaled_limit, acceleration=None, jerk=None
                ),
            )

    @property
    def all_end_effectors(self) -> list[EndEffector]:
        """
        :return: Every end effector of this robot, wherever it sits in the robot's parts.
        """
        return [part for part in self._robot_parts if isinstance(part, EndEffector)]

    @property
    def all_arms(self) -> list[Arm]:
        """
        :return: Every arm of this robot, wherever it sits in the robot's parts.
        """
        return [part for part in self._robot_parts if isinstance(part, Arm)]

    @property
    def all_sensors(self) -> list[Sensor]:
        """
        :return: Every sensor of this robot, wherever it sits in the robot's parts.
        """
        return [part for part in self._robot_parts if isinstance(part, Sensor)]

    # %% where the parts of this robot are read from

    @property
    def _parts_with_input_source(self) -> list[HasInputSource]:
        """
        The parts that can be told where they are read from.

        ..note:: Asked for explicitly rather than through a method every part answers,
            because a method on :class:`AbstractRobotPart` would shadow the mixin's.
        """
        return [
            robot_part
            for robot_part in self._robot_parts
            if isinstance(robot_part, HasInputSource)
        ]

    def use_real_sources(self, *, node: Node) -> None:
        """
        Read every part that declares a topic from what this robot publishes there.

        Parts that declare no topic keep reading the world they stand in.

        :param node: The ros node the messages are received on.
        """
        for robot_part in self._parts_with_input_source:
            if robot_part.topic_name is None:
                continue
            robot_part.use_real_source(node=node)

    def use_simulated_sources(self) -> None:
        """
        Read every part of this robot from the world it stands in again.
        """
        for robot_part in self._parts_with_input_source:
            robot_part.use_simulated_source()

    def get_input_synchronizers(self) -> list[InputSynchronizer]:
        """
        :return: The inputs a loop has to apply to keep this robot's parts on what the
            real robot reports.

        A part read from the world it stands in needs nothing applied, so a fully
        simulated robot has no inputs.
        """
        return [
            robot_part.source
            for robot_part in self._parts_with_input_source
            if isinstance(robot_part.source, InputSynchronizer)
        ]

    def get_torso(self) -> Torso:
        [torso] = [p for p in self._robot_parts if isinstance(p, Torso)]
        return torso

    def get_torso_if_specified(self) -> Torso | None:
        """
        :return: The robot's torso, or None for a robot built without one.
        """
        for part in self._robot_parts:
            if isinstance(part, Torso):
                return part
        return None

    def get_left_arm_if_specified(self) -> Arm | None:
        if isinstance(self, HasLeftRightArm):
            return self.left_arm
        for part in self._robot_parts:
            if isinstance(part, HasLeftRightArm):
                return part.left_arm
        return None

    def get_right_arm_if_specified(self) -> Arm | None:
        if isinstance(self, HasLeftRightArm):
            return self.right_arm
        for part in self._robot_parts:
            if isinstance(part, HasLeftRightArm):
                return part.right_arm
        return None

    def get_default_camera(self) -> RobotCamera:
        """
        Returns the default camera of the robot.
        """
        for robot_part in self._robot_parts:
            if isinstance(robot_part, RobotCamera) and robot_part.default_camera:
                return robot_part
        raise MissingDefaultCameraError(robot=type(self))

    @abstractmethod
    def _setup_collision_rules(self) -> None:
        """
        Sets up collision rules for the robot.
        """
