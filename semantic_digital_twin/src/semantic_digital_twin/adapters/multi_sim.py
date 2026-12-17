"""
Conversion of worlds into MultiSim simulations, with their cameras, lights and MuJoCo
properties.
"""

from __future__ import annotations

import logging
import inspect
import hashlib
import os
import tempfile
from pathlib import Path
from typing_extensions import Generic, Any, ClassVar, Iterator, TypeVar

import time
from datetime import timedelta
from functools import lru_cache
import trimesh
import PIL.ImageFile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import IntEnum, IntFlag, StrEnum
from types import NoneType
from uuid import UUID

import numpy
import mujoco
from numpy.typing import NDArray
from physics_simulators.mujoco_simulator import MujocoSimulator
from physics_simulators.base_simulator import (
    BaseSimulator,
    SimulatorState,
    SimulatorCallbackResult,
    SimulatorConstraints,
)
from krrood.adapters.json_field import JSONField
from krrood.adapters.json_serializer import ExternalClassJSONSerializer
from krrood.exceptions import UnboundGenericParameter
from krrood.patterns.classproperty import classproperty
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.utils import get_full_class_name, recursive_subclasses
from scipy.spatial.transform import Rotation
from trimesh.visual import TextureVisuals

from semantic_digital_twin.callbacks.callback import (
    ModelChangeCallback,
    StateChangeCallback,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.datastructures.unique_entity_names import UniqueEntityNames
from semantic_digital_twin.exceptions import (
    QuaternionConversionError,
    MujocoEntityNotFoundError,
    SimulationAlreadyRunningError,
    SimulationNotStartedError,
    UnrepresentableHeightOfAHeldBaseError,
    NotAWalkingRobotError,
    SnapshotDoesNotFitSimulationError,
)
from semantic_digital_twin.adapters.exceptions import ScrewJointUnsupportedByMujocoError
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Quaternion,
    RotationMatrix,
    Vector3Dimensional,
)
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor
from semantic_digital_twin.robots.robot_part_mixins import HasMobileBase
from semantic_digital_twin.robots.walking import (
    PhysicalBaseMode,
    PlanarVelocity,
    WalkingController,
    WalkingSenses,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    ScrewAxisConnection,
    ActiveConnection1DOF,
    FixedConnection,
    Connection6DoF,
    OmniDrive,
    DifferentialDrive,
    WheeledDrive,
)
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom
from semantic_digital_twin.world_description.world_state import WorldState
from semantic_digital_twin.world_description.derivatives import Derivatives
from semantic_digital_twin.world_description.geometry import (
    Box,
    Cylinder,
    Sphere,
    Shape,
    Mesh,
    MeshFileFormat,
)
from krrood_image.color import Color
from semantic_digital_twin.world_description.contact import (
    ContactFriction,
    ContactParameters,
)
from semantic_digital_twin.world_description.world_entity import (
    Region,
    Body,
    GravityCompensation,
    KinematicStructureEntity,
    Connection,
    WorldEntity,
    WorldEntityWithID,
    Actuator,
    PositionServo,
    VelocityServo,
)
from semantic_digital_twin.mixin import (
    SimulatorAttributeName,
    SimulatorAdditionalProperty,
    UniqueSimulatorProperty,
)
from semantic_digital_twin.world_description.world_modification import (
    AddKinematicStructureEntityModification,
    AddActuatorModification,
    AddConnectionModification,
    MoveBranchModification,
)
from krrood.patterns.called_positionally import called_positionally

logger = logging.getLogger(__name__)


def cas_pose_to_list(pose: HomogeneousTransformationMatrix3Dimensional) -> list[float]:
    """
    Converts a CAS TransformationMatrix to a list of 7 floats (position + quaternion).

    :param pose: The CAS TransformationMatrix to convert.
    :return: A list of 7 floats ([px, py, pz, qw, qx, qy, qz]) representing the position and quaternion.
    """
    pose = pose.evaluate()
    pos = pose[:3, 3]
    rotation_matrix = pose[:3, :3]
    try:
        quat = Rotation.from_matrix(rotation_matrix).as_quat(scalar_first=True)
    except Exception as e:
        raise QuaternionConversionError(rotation_matrix=rotation_matrix, reason=str(e))
    return [pos[0], pos[1], pos[2], quat[0], quat[1], quat[2], quat[3]]


class MujocoElementType(StrEnum):
    """
    A kind of element of a MuJoCo model that an entity of the world is added to a running
    simulation as.
    """

    BODY = "body"
    """
    A body, which a kinematic structure entity becomes.
    """

    JOINT = "joint"
    """
    A joint, which a connection becomes.
    """

    GEOM = "geom"
    """
    A geometry attached to a body, which a shape becomes.
    """

    ACTUATOR = "actuator"
    """
    An actuator, which an actuator of the world becomes.
    """


class MujocoActuatorProperty(StrEnum):
    """
    A property of a MuJoCo actuator that says what the actuator drives.
    """

    TARGET = "target"
    """
    The name of the joint or tendon the actuator drives.
    """

    TRANSMISSION_TYPE = "trntype"
    """
    Whether :attr:`TARGET` names a joint or a tendon.
    """


class MujocoContactDimensionality(IntEnum):
    """
    The dimensions MuJoCo resolves a contact in, its ``condim``, which decide which
    friction coefficients of the contact act. MuJoCo resolves a contact in
    :attr:`SLIDING` unless told otherwise, and in the more dimensions of its two geoms.

    For more information, see:
    https://mujoco.readthedocs.io/en/stable/modeling.html#contact
    """

    FRICTIONLESS = 1
    """
    Only the push along the contact normal; no friction acts.
    """

    SLIDING = 3
    """
    Sliding friction acts; the bodies are free to turn against each other.
    """

    SLIDING_AND_TORSIONAL = 4
    """
    Sliding and torsional friction act, so the bodies also resist turning around the
    contact normal.
    """

    SLIDING_TORSIONAL_AND_ROLLING = 6
    """
    Sliding, torsional and rolling friction act, so the bodies also resist rolling over
    each other.
    """

    @classmethod
    def from_friction(cls, *, friction: ContactFriction) -> MujocoContactDimensionality:
        """
        :param friction: The friction a geom offers.
        :return: The fewest dimensions in which every coefficient of `friction` that is
            not zero acts.
        """
        if friction.rolling != 0:
            return cls.SLIDING_TORSIONAL_AND_ROLLING
        if friction.torsional != 0:
            return cls.SLIDING_AND_TORSIONAL
        if friction.sliding != 0:
            return cls.SLIDING
        return cls.FRICTIONLESS

    def acting_friction(self, *, friction: ContactFriction) -> ContactFriction:
        """
        :param friction: The coefficients a geom declares.
        :return: The coefficients of `friction` that act in these dimensions, the others
            zero.
        """
        return ContactFriction(
            sliding=friction.sliding if self >= self.SLIDING else 0.0,
            torsional=(
                friction.torsional if self >= self.SLIDING_AND_TORSIONAL else 0.0
            ),
            rolling=(
                friction.rolling if self >= self.SLIDING_TORSIONAL_AND_ROLLING else 0.0
            ),
        )


class GeomVisibilityAndCollisionType(IntEnum):
    """
    Enumeration of geometric visibility and collision attributes.

    - Use VISIBLE_AND_COLLIDABLE_1 or VISIBLE_AND_COLLIDABLE_2 for geometries that should be both visible and collidable. These two values are equivalent and can be used for grouping.
    - Use ONLY_VISIBLE for geometries that are visible but not collidable (URDF: <visual>).
    - Use ONLY_COLLIDABLE for geometries that are collidable but not visible (URDF: <collision>).
    - UNDEFINED_1 and UNDEFINED_2 are placeholders used only when parsing from MuJoCo, and are treated as invisible by default.

    For more information, see:
    https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-geom
    """

    VISIBLE_AND_COLLIDABLE_1 = 0
    """
    Geometry is both visible and collidable (variant 1).
    """

    VISIBLE_AND_COLLIDABLE_2 = 1
    """
    Geometry is both visible and collidable (variant 2).
    """

    ONLY_VISIBLE = 2
    """
    Geometry is only visible, not collidable.
    """

    ONLY_COLLIDABLE = 3
    """
    Geometry is only collidable, not visible.
    """

    UNDEFINED_1 = 4
    """
    Undefined geometry type (variant 1).
    """

    UNDEFINED_2 = 5
    """
    Undefined geometry type (variant 2).
    """


@dataclass(eq=False, kw_only=True)
class MultiSimCamera(SimulatorAdditionalProperty):
    """
    Additional property representing a camera in MultiSim.
    """

    name: str = ""
    """
    The name of the camera.
    """

    body: Body | None = None
    """
    The body the camera is attached to.
    """


@dataclass(eq=False, kw_only=True)
class MultiSimLight(SimulatorAdditionalProperty):
    """
    Additional property representing a light in MultiSim.
    """

    name: str = ""
    """
    The name of the light.
    """

    body: Body | None = None
    """
    The body the light is attached to.
    """


@dataclass(kw_only=True)
class InertialConverter:
    """
    A converter to convert inertia representations to diagonal form and update the inertia quaternion accordingly.
    """

    mass: float
    """
    The mass of the body.
    """

    inertia_pos: Point3Dimensional
    """
    The position of the inertia frame relative to the body frame [x, y, z].
    """

    inertia_quat: Quaternion
    """
    The orientation of the inertia frame relative to the body frame as a quaternion [qw, qx, qy, qz].
    """

    diagonal_inertia: list[float]
    """
    The diagonal inertia tensor in the form [Ixx, Iyy, Izz].
    """

    def __post_init__(self):
        assert self.mass > 0, "Mass must be positive."
        assert len(self.diagonal_inertia) == 3, "Diagonal inertia must have 3 elements."
        assert all(i >= 0 for i in self.diagonal_inertia), (
            "Inertia values must be non-negative."
        )

    @staticmethod
    def _update_quaternion(
        *, quat: numpy.ndarray, eigenvectors: numpy.ndarray
    ) -> Quaternion:
        """
        Updates the inertia quaternion based on the eigenvectors of the inertia matrix.

        :param quat: The original inertia quaternion [qw, qx, qy, qz].
        :param eigenvectors: The eigenvectors of the inertia matrix.

        :return: The updated inertia quaternion [qw, qx, qy, qz].
        """
        R_orig = Rotation.from_quat(quat, scalar_first=True)  # type: ignore
        R_diag = Rotation.from_matrix(eigenvectors)  # type: ignore
        updated_quat = (R_orig * R_diag).as_quat(scalar_first=True)
        return Quaternion(
            x=updated_quat[1],
            y=updated_quat[2],
            z=updated_quat[3],
            w=updated_quat[0],
        )


@dataclass(kw_only=True)
class EntityConverter(ABC):
    """
    A converter to convert an entity object (WorldEntity, Shape, Connection) to a dictionary of properties for Multiverse simulator.
    """

    entity_type: ClassVar[type[Any]] = Any
    """
    The type of the entity to convert.
    """

    name_str: str = "name"
    """
    The key for the name property in the output dictionary.
    """

    @classmethod
    def convert(cls, *, entity: entity_type, **kwargs: Any) -> dict[str, Any]:  # type: ignore
        """
        Converts an entity object to a dictionary of properties for Multiverse simulator.

        :param entity: The object to convert.
        :return: A dictionary of properties.
        """
        for subclass in recursive_subclasses(cls) + [cls]:
            if (
                not inspect.isabstract(subclass)
                and not inspect.isabstract(subclass.entity_type)
                and type(entity) is subclass.entity_type
            ):
                entity_props = subclass()._convert(entity=entity, **kwargs)
                return subclass()._post_convert(
                    entity=entity, entity_props=entity_props, **kwargs
                )
        raise NotImplementedError(f"No converter found for entity type {type(entity)}.")

    def _convert(self, *, entity: entity_type, **kwargs: Any) -> dict[str, Any]:  # type: ignore
        """
        The actual conversion method to be implemented by subclasses.

        :param entity: The object to convert.
        :return: A dictionary of properties, by default containing the name.
        """
        if hasattr(entity, "name") and isinstance(entity.name, PrefixedName):
            resolved_name = entity.name.name
        elif hasattr(entity, "name") and isinstance(entity.name, str) and entity.name:
            # SimulatorAdditionalProperty entities (e.g. MultiSimCamera) carry a plain
            # string name rather than a PrefixedName; honor it if one was given.
            resolved_name = entity.name
        else:
            resolved_name = f"{type(entity).__name__.lower()}_{id(entity)}"
        return {self.name_str: resolved_name}

    @called_positionally
    @abstractmethod
    def _post_convert(
        self,
        *,
        entity: entity_type,
        entity_props: dict[str, Any],
        **kwargs: Any,  # type: ignore
    ) -> dict[str, Any]:
        """
        Post-processes the converted entity properties. This method can be overridden by subclasses to update the properties after conversion.

        :param entity: The object that was converted.
        :param entity_props: The dictionary of properties that was converted.
        :return: The updated dictionary of properties.
        """
        raise NotImplementedError


@dataclass(kw_only=True)
class KinematicStructureEntityConverter(EntityConverter, ABC):
    """
    Converts a KinematicStructureEntity object to a dictionary of body properties for Multiverse simulator.
    For inheriting classes, the following string attributes must be defined:
    - pos_str: The key for the position property in the output dictionary.
    - quat_str: The key for the quaternion property in the output dictionary.
    """

    entity_type: ClassVar[type[KinematicStructureEntity]] = KinematicStructureEntity
    pos_str: str = "pos"
    quat_str: str = "quat"

    def _convert(self, *, entity: entity_type, **kwargs: Any) -> dict[str, Any]:
        """
        Converts a KinematicStructureEntity object to a dictionary of body properties for Multiverse simulator.

        :param entity: The KinematicStructureEntity object to convert.
        :return: A dictionary of body properties, by default containing position and quaternion.
        """

        kinematic_structure_entity_props = EntityConverter._convert(self, entity=entity)
        # The simulator joint supplies the variable part, so the static frame must
        # exclude it (see Connection.reference_origin_expression).
        [
            px,
            py,
            pz,
            qx,
            qy,
            qz,
            qw,
        ] = entity.parent_connection.reference_origin_as_position_quaternion().evaluate()[
            0
        ]
        kinematic_structure_entity_pos = [px, py, pz]
        kinematic_structure_entity_quat = [qw, qx, qy, qz]
        kinematic_structure_entity_props.update(
            {
                self.pos_str: kinematic_structure_entity_pos,
                self.quat_str: kinematic_structure_entity_quat,
            }
        )
        return kinematic_structure_entity_props


@dataclass(kw_only=True)
class BodyConverter(KinematicStructureEntityConverter, ABC):
    """
    Converts a Body object to a dictionary of body properties for Multiverse simulator.
    """

    entity_type: ClassVar[type[WorldEntity]] = Body
    """
    The type of the entity to convert.
    """

    # Attributes for specifying body properties in the Mujoco simulator.

    mass_str: str = "mass"
    """
    The key for the mass property in the output dictionary.
    """

    inertia_pos_str: str = "inertia_pos"
    """
    The key for the inertia position property in the output dictionary.
    """

    inertia_quat_str: str = "inertia_quat"
    """
    The key for the inertia quaternion property in the output dictionary.
    """

    diagonal_inertia_str: str = "diagonal_inertia"
    """
    The key for the diagonal inertia tensor property in the output dictionary.
    """

    def _convert(self, *, entity: Body, **kwargs: Any) -> dict[str, Any]:
        """
        Converts a Body object to a dictionary of body properties for Multiverse simulator.

        :param entity: The Body object to convert.
        :return: A dictionary of body properties, including additional mass and inertia properties.
        """
        body_props = KinematicStructureEntityConverter._convert(self, entity=entity)
        inertial = HasRootBody.material_inertial(body=entity)
        if inertial is not None:
            mass = inertial.mass
            inertia_pos = inertial.center_of_mass.to_np()[:3]
            inertia = inertial.inertia
            principal_moments, principal_axes = inertia.to_principal_moments_and_axes()
            diagonal_inertia = principal_moments.data
            inertia_quat = principal_axes.to_rotation_matrix().quaternion.to_np()
            inertia_quat[:] = (
                inertia_quat[3],
                inertia_quat[0],
                inertia_quat[1],
                inertia_quat[2],
            )  # Convert from (x, y, z, w) to (w, x, y, z)
            body_props.update(
                {
                    self.mass_str: mass,
                    self.inertia_pos_str: inertia_pos,
                    self.inertia_quat_str: inertia_quat,
                    self.diagonal_inertia_str: diagonal_inertia,
                }
            )
        return body_props


@dataclass(kw_only=True)
class RegionConverter(KinematicStructureEntityConverter, ABC):
    """
    Converts a Region object to a dictionary of region properties for Multiverse simulator.
    """

    entity_type: ClassVar[type[WorldEntity]] = Region
    """
    The type of the entity to convert.
    """


@dataclass(kw_only=True)
class ShapeConverter(EntityConverter, ABC):
    """
    Converts a Shape object to a dictionary of shape properties for Multiverse simulator.
    """

    entity_type: ClassVar[type[Shape]] = Shape
    """
    The type of the entity to convert.
    """

    pos_str: str = "pos"
    """
    The key for the shape position property in the output dictionary.
    """

    quat_str: str = "quat"
    """
    The key for the shape quaternion property in the output dictionary.
    """

    rgba_str: str = "rgba"
    """
    The key for the shape RGBA color property in the output dictionary.
    """

    def _convert(self, *, entity: Shape, **kwargs: Any) -> dict[str, Any]:
        """
        Converts a Shape object to a dictionary of shape properties for Multiverse simulator.

        :param entity: The Shape object to convert.
        :return: A dictionary of shape properties, by default containing position, quaternion, and RGBA color.
        """
        geom_props = EntityConverter._convert(self, entity=entity, **kwargs)
        px, py, pz, qw, qx, qy, qz = cas_pose_to_list(entity.origin)
        geom_pos = [px, py, pz]
        geom_quat = [qw, qx, qy, qz]
        r, g, b, a = (
            entity.color.red,
            entity.color.green,
            entity.color.blue,
            entity.color.opacity,
        )
        geom_color = [r, g, b, a]
        geom_props.update(
            {
                self.pos_str: geom_pos,
                self.quat_str: geom_quat,
                self.rgba_str: geom_color,
            }
        )
        if entity.texture is not None:
            geom_props["texture_file_path"] = entity.texture.file_path
            geom_props["texture_repeat"] = entity.texture.repeat
            geom_props["texture_uniform"] = entity.texture.uniform
        return geom_props


@dataclass(kw_only=True)
class BoxConverter(ShapeConverter, ABC):
    """
    Converts a Box object to a dictionary of box properties for Multiverse simulator.
    """

    entity_type: ClassVar[type[Box]] = Box


@dataclass(kw_only=True)
class SphereConverter(ShapeConverter, ABC):
    """
    Converts a Sphere object to a dictionary of sphere properties for Multiverse simulator.
    """

    entity_type: ClassVar[type[Sphere]] = Sphere


@dataclass(kw_only=True)
class CylinderConverter(ShapeConverter, ABC):
    """
    Converts a Cylinder object to a dictionary of cylinder properties for Multiverse simulator.
    """

    entity_type: ClassVar[type[Cylinder]] = Cylinder


@dataclass(kw_only=True)
class MeshConverter(ShapeConverter, ABC):
    """
    Converts a Mesh object to a dictionary of mesh properties for Multiverse simulator.
    """

    entity_type: ClassVar[type[Mesh]] = Mesh


@dataclass(kw_only=True)
class ConnectionConverter(EntityConverter, ABC):
    """
    Converts a Connection object to a dictionary of joint properties for Multiverse simulator.
    """

    entity_type: ClassVar[type[Connection]] = Connection
    """
    The type of the entity to convert.
    """

    def _convert(self, *, entity: Connection, **kwargs: Any) -> dict[str, Any]:
        """
        Converts a Connection object to a dictionary of joint properties for Multiverse simulator.

        :param entity: The Connection object to convert.
        :return: A dictionary of joint properties.
        """
        return EntityConverter._convert(self, entity=entity)


@dataclass(kw_only=True)
class Connection1DOFConverter(ConnectionConverter, ABC):
    """
    Converts an ActiveConnection1DOF object to a dictionary of joint properties for Multiverse simulator.
    """

    entity_type: ClassVar[type[ActiveConnection1DOF]] = ActiveConnection1DOF
    """
    The type of the entity to convert.
    """

    axis_str: str = "axis"
    """
    The key for the joint axis property in the output dictionary.
    """

    range_str: str = "range"
    """
    The key for the joint range property in the output dictionary.
    """

    pos_str: str = "pos"
    """
    The key for the joint position property in the output dictionary.
    """

    quat_str: str = "quat"
    """
    The key for the joint quaternion property in the output dictionary.
    """

    armature_str: str = "armature"
    """
    The key for the joint armature property in the output dictionary.
    """

    dry_friction_str: str = "dry_friction"
    """
    The key for the joint dry friction property in the output dictionary.
    """

    damping_str: str = "damping"
    """
    The key for the joint damping property in the output dictionary.
    """

    def _convert(
        self, *, entity: ActiveConnection1DOF, **kwargs: Any
    ) -> dict[str, Any]:
        """
        Converts an ActiveConnection1DOF object to a dictionary of joint properties for Multiverse simulator.

        :param entity: The ActiveConnection1DOF object to convert.
        :return: A dictionary of joint properties, including additional range, armature, dry friction, and damping properties.
        """
        joint_props = ConnectionConverter._convert(self, entity=entity)
        dofs = list(entity.dofs)
        assert len(dofs) == 1, "ActiveConnection1DOF must have exactly one DOF."
        dof = dofs[0]
        # entity.dof, not the raw dof: it applies this connection's own multiplier and
        # sign, which a negative-multiplier mimic (a gripper's second finger) needs to
        # get its own displayed range rather than the shared raw dof's.
        adjusted_limits = entity.dof.limits
        joint_range = [adjusted_limits.lower.position, adjusted_limits.upper.position]
        if any([r is None for r in joint_range]):
            joint_range = [0, 0]
        joint_props.update(
            {
                self.range_str: joint_range,
                self.armature_str: entity.dynamics.armature,
                self.dry_friction_str: entity.dynamics.dry_friction,
                self.damping_str: entity.dynamics.damping,
            }
        )
        if dof.name.name != joint_props["name"] and dof.name.name != "dof":
            joint_props["equality_joint"] = {
                "joint": dof.name.name,
                "polynomial_coefficients": [entity.offset, entity.multiplier, 0, 0, 0],
            }
        return joint_props


@dataclass(kw_only=True)
class ConnectionScrewAxisConverter(Connection1DOFConverter, ABC):
    """
    Converts a ScrewAxisConnection object to a dictionary of joint properties for
    Multiverse simulator.
    """

    entity_type: ClassVar[type[ScrewAxisConnection]] = ScrewAxisConnection
    """
    The type of the entity to convert.
    """

    def _convert(self, *, entity: ScrewAxisConnection, **kwargs: Any) -> dict[str, Any]:
        """
        :param entity: The screw axis connection to convert.
        :return: The joint properties of :class:`Connection1DOFConverter`, and the
            joint's position, orientation and axis in the child's frame.
        """
        joint_props = super()._convert(entity=entity, **kwargs)
        # MuJoCo turns a hinge about the line through the joint's position, so the joint
        # sits on the screw axis, which need not pass through the connection frame's
        # origin.
        child_T_frame_on_axis = (
            entity.connection_T_child_expression.inverse()
            @ entity.connection_T_frame_on_axis
        )
        px, py, pz, qw, qx, qy, qz = cas_pose_to_list(child_T_frame_on_axis)
        joint_props.update(
            {
                self.pos_str: [px, py, pz],
                self.quat_str: [qw, qx, qy, qz],
                self.axis_str: entity.screw_axis.unit_direction.to_np().tolist()[:3],
            }
        )
        return joint_props


@dataclass(kw_only=True)
class Connection6DOFConverter(ConnectionConverter, ABC):
    """
    Converts a Connection6DoF object to a dictionary of 6DoF joint properties for Multiverse simulator.
    """

    entity_type: ClassVar[type[Connection6DoF]] = Connection6DoF
    """
    The type of the entity to convert.
    """

    def _convert(self, *, entity: Connection6DoF, **kwargs: Any) -> dict[str, Any]:
        """
        Converts a Connection6DoF object to a dictionary of joint properties for Multiverse simulator.

        :param entity: The Connection6DoF object to convert.
        :return: A dictionary of joint properties.
        """
        joint_props = ConnectionConverter._convert(self, entity=entity)
        assert len(entity.dofs) == 7, "Connection6DoF must have exactly six DOFs."
        return joint_props


@dataclass(kw_only=True)
class ActuatorConverter(EntityConverter, ABC):
    """
    Converts an Actuator object to a dictionary of actuator properties for Multiverse simulator.
    """

    entity_type: ClassVar[type[Actuator]] = Actuator
    """
    The type of the entity to convert.
    """

    def _convert(self, *, entity: Actuator, **kwargs: Any) -> dict[str, Any]:
        """
        Converts an Actuator object to a dictionary of joint properties for Multiverse simulator.

        :param entity: The Actuator object to convert.
        :return: A dictionary of actuator properties, by default containing list of DOF names.
        """
        actuator_props = EntityConverter._convert(self, entity=entity)
        actuator_props["dof_names"] = [dof.name.name for dof in entity.dofs]
        return actuator_props


@dataclass(kw_only=True)
class CameraConverter(EntityConverter, ABC):
    """
    Converts a Camera object to a dictionary of camera properties for Multiverse simulator.
    """

    entity_type: ClassVar[type[MultiSimCamera]] = MultiSimCamera
    """
    The type of the entity to convert.
    """

    def _convert(self, *, entity: MultiSimCamera, **kwargs: Any) -> dict[str, Any]:
        """
        Converts a Camera object to a dictionary of camera properties for Multiverse simulator.

        :param entity: The Camera object to convert.
        :return: A dictionary of camer properties, by default containing list of DOF names.
        """
        camera_props = EntityConverter._convert(self, entity=entity)
        camera_props["body"] = entity.body.name.name
        return camera_props


@dataclass(kw_only=True)
class LightConverter(EntityConverter, ABC):
    """
    Converts a Light object to a dictionary of light properties for Multiverse simulator.
    """

    entity_type: ClassVar[type[MultiSimLight]] = MultiSimLight
    """
    The type of the entity to convert.
    """

    def _convert(self, *, entity: MultiSimLight, **kwargs: Any) -> dict[str, Any]:
        """
        Converts a Light object to a dictionary of light properties for Multiverse simulator.

        :param entity: The Light object to convert.
        :return: A dictionary of light properties, by default containing the parent body's name.
        """
        light_props = EntityConverter._convert(self, entity=entity)
        light_props["body"] = entity.body.name.name
        return light_props


@dataclass(kw_only=True)
class MujocoActuator(UniqueSimulatorProperty):
    """
    Represents a MuJoCo-specific actuator in the world model.
    For more information, see: https://mujoco.readthedocs.io/en/stable/XMLreference.html#actuator-general
    """

    activation_limited: mujoco.mjtLimited = field(
        default=mujoco.mjtLimited.mjLIMITED_AUTO,
        metadata=SimulatorAttributeName(attribute_name="actlimited").as_dict(),
    )
    """
    If mujoco.mjtLimited.mjLIMITED_TRUE, the internal state (activation) associated with this actuator is automatically clamped to actrange at runtime. 
    If mujoco.mjtLimited.mjLIMITED_FALSE, activation clamping is disabled. 
    If mujoco.mjtLimited.mjLIMITED_AUTO and autolimits is set in compiler, activation clamping will automatically be set to mujoco.mjtLimited.mjLIMITED_TRUE if activation_range is defined without explicitly setting this attribute to mujoco.mjtLimited.mjLIMITED_TRUE. 
    """

    activation_range: list[float] = field(
        default_factory=lambda: [0.0, 0.0],
        metadata=SimulatorAttributeName(attribute_name="actrange").as_dict(),
    )
    """
    Range for clamping the activation state. The first value must be no greater than the second value.
    """

    control_limited: mujoco.mjtLimited = field(
        default=mujoco.mjtLimited.mjLIMITED_AUTO,
        metadata=SimulatorAttributeName(attribute_name="ctrllimited").as_dict(),
    )
    """
    If mujoco.mjtLimited.mjLIMITED_TRUE, the control input to this actuator is automatically clamped to ctrl_range at runtime. 
    If mujoco.mjtLimited.mjLIMITED_FALSE, control input clamping is disabled. 
    If mujoco.mjtLimited.mjLIMITED_AUTO and autolimits is set in compiler, control clamping will automatically be set to mujoco.mjtLimited.mjLIMITED_TRUE if ctrl_range is defined without explicitly setting this attribute to mujoco.mjtLimited.mjLIMITED_TRUE.
    """

    control_range: list[float] = field(
        default_factory=lambda: [0.0, 0.0],
        metadata=SimulatorAttributeName(attribute_name="ctrlrange").as_dict(),
    )
    """
    The range of the control input.
    """

    force_limited: mujoco.mjtLimited = field(
        default=mujoco.mjtLimited.mjLIMITED_AUTO,
        metadata=SimulatorAttributeName(attribute_name="forcelimited").as_dict(),
    )
    """
    If mujoco.mjtLimited.mjLIMITED_TRUE, the force output of this actuator is automatically clamped to force_range at runtime. 
    If mujoco.mjtLimited.mjLIMITED_FALSE, force clamping is disabled. 
    If mujoco.mjtLimited.mjLIMITED_AUTO and autolimits is set in compiler, force clamping will automatically be set to mujoco.mjtLimited.mjLIMITED_TRUE if force_range is defined without explicitly setting this attribute to mujoco.mjtLimited.mjLIMITED_TRUE.
    """

    force_range: list[float] = field(
        default_factory=lambda: [0.0, 0.0],
        metadata=SimulatorAttributeName(attribute_name="forcerange").as_dict(),
    )
    """
    Range for clamping the force output. The first value must be no greater than the second value.
    """

    bias_parameters: list[float] = field(
        default_factory=lambda: [0.0] * 10,
        metadata=SimulatorAttributeName(attribute_name="biasprm").as_dict(),
    )
    """
    Bias parameters. The affine bias type uses three parameters.
    """

    bias_type: mujoco.mjtBias = field(
        default=mujoco.mjtBias.mjBIAS_NONE,
        metadata=SimulatorAttributeName(attribute_name="biastype").as_dict(),
    )
    """
    The keywords have the following meaning:
    mujoco.mjtBias.mjBIAS_NONE:     bias_term = 0
    mujoco.mjtBias.mjBIAS_AFFINE:   bias_term = biasprm[0] + biasprm[1]*length + biasprm[2]*velocity
    mujoco.mjtBias.mjBIAS_MUSCLE:   bias_term = mju_muscleBias(…)
    mujoco.mjtBias.mjBIAS_USER:     bias_term = mjcb_act_bias(…)
    """

    dynamics_parameters: list[float] = field(
        default_factory=lambda: [1.0] + [0.0] * 9,
        metadata=SimulatorAttributeName(attribute_name="dynprm").as_dict(),
    )
    """
    Activation dynamics parameters.
    """

    dynamics_type: mujoco.mjtDyn = field(
        default=mujoco.mjtDyn.mjDYN_NONE,
        metadata=SimulatorAttributeName(attribute_name="dyntype").as_dict(),
    )
    """
    Activation dynamics type for the actuator.
    The keywords have the following meaning:
    mujoco.mjtDyn.mjDYN_NONE:           No internal state
    mujoco.mjtDyn.mjDYN_INTEGRATOR:     act_dot = ctrl
    mujoco.mjtDyn.mjDYN_FILTER:         act_dot = (ctrl - act) / dynprm[0]
    mujoco.mjtDyn.mjDYN_FILTEREXACT:    Like filter but with exact integration
    mujoco.mjtDyn.mjDYN_MUSCLE:         act_dot = mju_muscleDynamics(…)
    mujoco.mjtDyn.mjDYN_USER:           act_dot = mjcb_act_dyn(…)
    """

    gain_parameters: list[float] = field(
        default_factory=lambda: [0.0] * 10,
        metadata=SimulatorAttributeName(attribute_name="gainprm").as_dict(),
    )
    """
    Gain parameters.
    """

    gain_type: mujoco.mjtGain = field(
        default=mujoco.mjtGain.mjGAIN_FIXED,
        metadata=SimulatorAttributeName(attribute_name="gaintype").as_dict(),
    )
    """
    The gain and bias together determine the output of the force generation mechanism, which is currently assumed to be affine.
    The keywords have the following meaning:
    mujoco.mjtGain.mjGAIN_FIXED:    gain_term = gainprm[0]
    mujoco.mjtGain.mjGAIN_AFFINE:   gain_term = gain_prm[0] + gain_prm[1]*length + gain_prm[2]*velocity
    mujoco.mjtGain.mjGAIN_MUSCLE:   gain_term = mju_muscleGain(…)
    mujoco.mjtGain.mjGAIN_USER:     gain_term = mjcb_act_gain(…)
    """

    @classmethod
    def create_servo(cls, *, servo: PositionServo) -> MujocoActuator:
        """
        The MuJoCo actuator realising a position servo: a PD law with the servo's
        gains, clamped to its torque limit and to the driven degree of freedom's own
        position limits, if it has any.

        :param servo: The servo to realise; it drives exactly one degree of freedom.
        :return: The actuator.
        """
        gains = servo.gains
        [degree_of_freedom] = servo.dofs
        limits = degree_of_freedom.limits
        actuator = cls(
            dynamics_type=mujoco.mjtDyn.mjDYN_NONE,
            gain_type=mujoco.mjtGain.mjGAIN_FIXED,
            gain_parameters=[gains.stiffness] + [0.0] * 9,
            bias_type=mujoco.mjtBias.mjBIAS_AFFINE,
            bias_parameters=[0.0, -gains.stiffness, -gains.damping] + [0.0] * 7,
            force_range=[-gains.torque_limit, gains.torque_limit],
        )
        if limits.lower.position is None or limits.upper.position is None:
            actuator.control_limited = mujoco.mjtLimited.mjLIMITED_FALSE
            return actuator
        actuator.control_range = [limits.lower.position, limits.upper.position]
        return actuator

    @classmethod
    def create_velocity_servo(cls, *, servo: VelocityServo) -> MujocoActuator:
        """
        The MuJoCo actuator realising a velocity servo: a force proportional to the
        difference between the commanded and the actual velocity, clamped to the
        servo's torque limit. The commanded velocity itself is not clamped, since the
        joint it reaches may move along other axes than the degree of freedom the
        servo drives.

        :param servo: The servo to realise; it drives exactly one degree of freedom.
        :return: The actuator.
        """
        gains = servo.gains
        return cls(
            dynamics_type=mujoco.mjtDyn.mjDYN_NONE,
            gain_type=mujoco.mjtGain.mjGAIN_FIXED,
            gain_parameters=[gains.damping] + [0.0] * 9,
            bias_type=mujoco.mjtBias.mjBIAS_AFFINE,
            bias_parameters=[0.0, 0.0, -gains.damping] + [0.0] * 7,
            force_range=[-gains.torque_limit, gains.torque_limit],
            control_limited=mujoco.mjtLimited.mjLIMITED_FALSE,
        )


@dataclass(kw_only=True)
class MujocoCamera(MultiSimCamera):
    """
    Additional property representing a MuJoCo camera in the world model.
    """

    name: str = ""
    """
    Name of the camera.
    """

    mode: mujoco.mjtCamLight = mujoco.mjtCamLight.mjCAMLIGHT_FIXED
    """
    This attribute specifies how the camera position and orientation in world coordinates are computed in forward kinematics 
    (which in turn determine what the camera sees).
    """

    orthographic: bool = False
    """
    Whether the camera uses a perspective projection (the default) or an orthographic projection.
    Setting this attribute changes the semantic of the fovy attribute.
    """

    fovy: float = 45.0
    """
    Vertical field-of-view of the camera.
    """

    resolution: list[float] = field(default_factory=lambda: [1, 1])
    """
    Resolution of the camera in pixels [width height].
    """

    focal_length: list[float] = field(default_factory=lambda: [0, 0])
    """
    Focal length of the camera in length units. It is mutually exclusive with fovy.
    """

    focal_pixel: list[float] = field(default_factory=lambda: [0, 0])
    """
    Focal length of the camera in pixel units. If both focal and focalpixel are specified, the former is ignored.
    """

    principal_length: list[float] = field(default_factory=lambda: [0, 0])
    """
    Offset of the principal point of the camera with respect to the camera center in length units. It is mutually exclusive with fovy.
    """

    principal_pixel: list[float] = field(default_factory=lambda: [0, 0])
    """
    Offset of the principal point of the camera with respect to the camera center in pixel units. 
    If both principal and principalpixel are specified, the former is ignored.
    """

    sensor_size: list[float] = field(default_factory=lambda: [0, 0])
    """
    Size of the camera sensor in length units. It is mutually exclusive with fovy.
    """

    inter_pupilary_distance: float = 0.068
    """
    Inter-pupilary distance. This attribute only has an effect during stereoscopic rendering.
    """

    position: list[float] = field(default_factory=lambda: [0, 0, 0])
    """
    Position of the camera frame.
    """

    quaternion: list[float] = field(default_factory=lambda: [1, 0, 0, 0])
    """
    Orientation of the camera frame.
    """

    @staticmethod
    def _look_at_rotation(
        *,
        camera_position: Point3Dimensional,
        target_position: Point3Dimensional,
    ) -> RotationMatrix:
        """
        Computes the world-frame orientation of a camera at ``camera_position`` looking at
        ``target_position``, following MuJoCo's convention (camera looks down its local -Z
        axis, +Y is up).

        :param camera_position: The world-frame position of the camera.
        :param target_position: The world-frame position the camera should look at.
        :return: The camera's world-frame orientation.
        """
        forward = target_position - camera_position
        forward.scale(a=1)
        up_hint = Vector3Dimensional.Z()
        if abs(float(forward.dot(other=up_hint).to_np().item())) > 0.99:
            up_hint = Vector3Dimensional.Y()

        z_axis = -forward
        x_axis = up_hint.cross(other=z_axis)
        x_axis.scale(a=1)
        return RotationMatrix.from_vectors(x=x_axis, z=z_axis)

    @classmethod
    def overview_pose(
        cls,
        *,
        bounds: numpy.ndarray,
        minimum_distance: float = 1.0,
        distance_factor: float = 1.5,
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Computes a fixed diagonal viewpoint that frames an axis-aligned bounding box.

        :param bounds: A ``(2, 3)`` array of the scene's ``[minimum, maximum]`` corners.
        :param minimum_distance: Floor (in meters) for the camera's distance to the box center,
            so a box that collapses to a point still gets a sensibly framed camera.
        :param distance_factor: Multiplier applied to the box's bounding diagonal to place the camera.
        :return: The framing camera's world-frame pose.
        """
        minimum = Point3Dimensional.from_iterable(data=bounds[0])
        maximum = Point3Dimensional.from_iterable(data=bounds[1])
        diagonal_vector = maximum - minimum
        center = minimum + diagonal_vector * 0.5
        diagonal = float(diagonal_vector.norm().to_np().item())
        distance = max(diagonal, minimum_distance) * distance_factor
        direction = Vector3Dimensional.from_iterable(data=[1.0, -1.0, 1.0])
        direction.scale(a=1)
        position = center + direction * distance
        rotation = cls._look_at_rotation(
            camera_position=position, target_position=center
        )
        return HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
            point=position, rotation_matrix=rotation
        )


@dataclass(kw_only=True)
class MujocoLight(MultiSimLight):
    """
    Additional property representing a MuJoCo light in the world model.
    For more information, see: https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-light
    """

    name: str = ""
    """
    Name of the light.
    """

    mode: mujoco.mjtCamLight = mujoco.mjtCamLight.mjCAMLIGHT_FIXED
    """
    This attribute specifies how the light position and orientation in world coordinates are computed in forward kinematics.
    """

    directional: bool = False
    """
    Whether the light is directional (parallel rays, e.g. sunlight) or a positional point/spot light.
    """

    active: bool = True
    """
    Whether the light is active.
    """

    cast_shadow: bool = True
    """
    Whether this light casts shadows.
    """

    position: list[float] = field(default_factory=lambda: [0, 0, 0])
    """
    Position of the light frame.
    """

    direction: list[float] = field(default_factory=lambda: [0, 0, -1])
    """
    Direction the light points in, relevant only for directional and spot lights.
    """

    ambient: list[float] = field(default_factory=lambda: [0, 0, 0])
    """
    Ambient color of the light, as ``[r, g, b]``.
    """

    diffuse: list[float] = field(default_factory=lambda: [0.7, 0.7, 0.7])
    """
    Diffuse color of the light, as ``[r, g, b]``.
    """

    specular: list[float] = field(default_factory=lambda: [0.3, 0.3, 0.3])
    """
    Specular color of the light, as ``[r, g, b]``.
    """

    attenuation: list[float] = field(default_factory=lambda: [1, 0, 0])
    """
    Constant, linear, and quadratic attenuation coefficients for a positional light.
    """

    cutoff: float = 45.0
    """
    Cutoff angle, in degrees, for a spot light.
    """

    exponent: float = 10.0
    """
    Spotlight attenuation exponent for a spot light.
    """

    bulb_radius: float = 0.02
    """
    Radius of the light's bulb, used for soft shadows.
    """


# %% json of MuJoCo's enums


class MujocoEnumJSONKey(StrEnum):
    """
    The keys of a serialized MuJoCo enum member besides its type.
    """

    VALUE = "value"
    """
    The integer MuJoCo gives the member.
    """


@dataclass(kw_only=True)
class MujocoEnumJSONSerializer(ExternalClassJSONSerializer[None]):
    """
    Json serializer for the enums MuJoCo defines, such as :class:`mujoco.mjtLimited`,
    so that the simulator properties carrying them can be synchronized.

    The enums are bound from C and share no Python base class, which is why T is set to
    None and they are recognized by the module that defines them.
    """

    @classmethod
    def to_json(cls, *, instance: Any, **kwargs) -> dict[str, Any]:
        return {
            JSONField.TYPE: get_full_class_name(instance.__class__),
            MujocoEnumJSONKey.VALUE: int(instance),
        }

    @classmethod
    def from_json(cls, *, data: dict[str, Any], clazz: type, **kwargs: Any) -> Any:
        return clazz(data[MujocoEnumJSONKey.VALUE])

    @classmethod
    def matches_generic_type(cls, *, clazz: type) -> bool:
        return clazz.__module__ == mujoco.mjtLimited.__module__


@dataclass(kw_only=True)
class MujocoEquality(SimulatorAdditionalProperty):
    """
    Additional properties representing a MuJoCo equality constraint in the world model.
    """

    type: mujoco.mjtEq = field(kw_only=True)
    """
    The type of the equality constraint.
    """

    object_type: mujoco.mjtObj = field(kw_only=True)
    """
    The type of the objects being constrained.
    """

    name_1: str = field(kw_only=True)
    """
    The name of the first entity being constrained.
    """

    name_2: str = field(kw_only=True)
    """
    The name of the second entity being constrained.
    """

    data: list[float] = field(kw_only=True)
    """
    The data associated with the equality constraint.
    """


@dataclass(kw_only=True)
class MujocoTendon(SimulatorAdditionalProperty):
    """
    Additional properties representing a MuJoCo tendon in the world model.
    """

    name: str = ""
    """
    Name of the tendon.
    """

    actuator_force_limited: mujoco.mjtLimited = mujoco.mjtLimited.mjLIMITED_AUTO
    """
    This attribute specifies whether actuator forces acting on the tendon should be clamped.
    """

    actuator_force_range: list[float] = field(default_factory=lambda: [0.0, 0.0])
    """
    Range for clamping total actuator forces acting on this tendon.
    """

    armature: float = 0.0
    """
    Inertia associated with changes in tendon length.
    """

    damping: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """
    Damping coefficient. A positive value generates a damping force (linear in velocity) acting along the tendon.
    """

    frictionloss: float = 0.01
    """
    Friction loss caused by dry friction. To enable friction loss, set this attribute to a positive value.
    """

    group: int = 0
    """
    Defaults class for setting unspecified attributes.
    """

    limited: mujoco.mjtLimited = mujoco.mjtLimited.mjLIMITED_AUTO
    """
    If this attribute is “true”, the length limits defined by the range attribute below are imposed by the constraint solver. 
    If this attribute is “auto”, and autolimits is set in compiler, length limits will be enabled if range is defined.
    """

    margin: float = 0.0
    """
    The limit constraint becomes active when the absolute value of the difference between the tendon length and either limit of the specified range falls below this margin. 
    """

    material: str = ""
    """
    Material used to set the appearance of the tendon.
    """

    range: list[float] = field(default_factory=lambda: [0.0, 0.0])
    """
    Range of allowed tendon lengths.
    """

    rgba: Color = field(
        default_factory=lambda: Color.from_red_green_blue(
            red=0.5, green=0.5, blue=0.5, opacity=1
        )
    )
    """
    Color and transparency of the tendon.
    """

    solver_impedance_friction: list[float] = field(
        default_factory=lambda: [0.9, 0.95, 0.001, 0.5, 2]
    )
    """
    Constraint solver parameters for simulating dry friction in the tendon.
    """

    solver_impedance_limit: list[float] = field(
        default_factory=lambda: [0.9, 0.95, 0.001, 0.5, 2]
    )
    """
    Constraint solver parameters for simulating tendon limits.
    """

    solver_reference_friction: list[float] = field(default_factory=lambda: [0.02, 1.0])
    """
    Constraint solver parameters for simulating dry friction in the tendon.
    """

    solver_reference_limit: list[float] = field(default_factory=lambda: [0.02, 1.0])
    """
    Constraint solver parameters for simulating tendon limits.
    """

    spring_length: list[float] = field(default_factory=lambda: [-1.0, -1.0])
    """
    Spring resting position, can take either one or two values. If one value is given, it corresponds to the length of the tendon at rest.
    """

    stiffness: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """
    Stiffness coefficient. A positive value generates a spring force (linear in position) acting along the tendon.
    """

    width: float = 0.003
    """
    Radius of the cross-section area of the spatial tendon, used for rendering. 
    Parts of the tendon that wrap around geom obstacles are rendered with reduced width.
    """

    joints: dict[str, float] = field(default_factory=dict)
    """
    This element adds a joint to the computation of the fixed tendon length.
    The position or angle of each included joint is multiplied by the corresponding coef value, 
    and added up to obtain the tendon length.
    """


class ContactCategories(IntFlag):
    """
    A set of MuJoCo's 32 contact categories, one bit each.

    Only the first category has a name: MuJoCo puts every geom into it by default, so by
    default every geom collides with every other one. Every other bit is a category of
    the model's own choosing, so a mask may hold bits beyond the named ones.
    """

    NONE = 0
    """
    No category at all.
    """

    DEFAULT = 1
    """
    The category MuJoCo puts every geom into unless told otherwise.
    """


@dataclass(eq=False, kw_only=True)
class MujocoGeom(UniqueSimulatorProperty):
    """
    An additional property declaring that a Shape is a MujocoGeom.
    """

    contact_type: ContactCategories = field(
        default=ContactCategories.DEFAULT,
        metadata=SimulatorAttributeName(attribute_name="contype").as_dict(),
    )
    """
    Which contact categories this geom offers when it presses into another geom;
    MuJoCo's ``contype``.

    A contact between geoms A and B is generated only if A offers a category B accepts
    or B offers one A accepts, i.e. ``A.contact_type & B.contact_affinity`` or
    ``B.contact_type & A.contact_affinity`` is nonzero. Clearing this mask stops the
    geom from initiating a contact while other geoms can still collide into it.
    """

    contact_affinity: ContactCategories = field(
        default=ContactCategories.DEFAULT,
        metadata=SimulatorAttributeName(attribute_name="conaffinity").as_dict(),
    )
    """
    Which contact categories this geom accepts pressing into it; MuJoCo's
    ``conaffinity``. Clearing it makes nothing collide with the geom.
    """


@dataclass(eq=False, kw_only=True)
class MujocoJoint(UniqueSimulatorProperty):
    """
    An additional property declaring that a Connection is a MujocoJoint.
    """

    stiffness: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """
    The stiffness of the joint.
    """

    actuator_force_range: list[float] = field(default_factory=lambda: [0.0, 0.0])
    """
    Range for clamping total actuator forces acting on this joint. 
    It is available only for scalar joints (hinge and slider) and ignored for ball and free joints.
    The compiler expects the first value to be smaller than the second value.
    """


@dataclass(eq=False, kw_only=True)
class MujocoBody(UniqueSimulatorProperty):
    """
    Additional properties representing a MuJoCo body in the world model.
    """

    motion_capture: bool = False
    """
    If True, the body is treated as a motion capture body.
    """


@dataclass(kw_only=True)
class MujocoConverter(EntityConverter, ABC):
    """
    Base of the converters that turn world entities into the properties of MuJoCo
    elements.
    """


@dataclass(kw_only=True)
class MujocoKinematicStructureEntityConverter(
    MujocoConverter, KinematicStructureEntityConverter, ABC
):
    """
    Converts a kinematic structure entity to the properties of a MuJoCo body.
    """

    pos_str: str = "pos"
    quat_str: str = "quat"


@dataclass(kw_only=True)
class MujocoBodyConverter(MujocoKinematicStructureEntityConverter, BodyConverter):
    """
    Converts a body to the properties of a MuJoCo body.
    """

    mass_str: str = "mass"
    inertia_pos_str: str = "ipos"
    inertia_quat_str: str = "iquat"
    diagonal_inertia_str: str = "inertia"

    @called_positionally
    def _post_convert(
        self, *, entity: Body, entity_props: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        return entity_props


@dataclass(kw_only=True)
class MujocoRegionConverter(MujocoKinematicStructureEntityConverter, RegionConverter):
    """
    Converts a region to the properties of a MuJoCo body.
    """

    @called_positionally
    def _post_convert(
        self, *, entity: Region, entity_props: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        return entity_props


@dataclass(kw_only=True)
class MujocoGeomConverter(MujocoConverter, ShapeConverter, ABC):
    """
    Converts a shape to the properties of a MuJoCo geom, visible and collidable
    as the conversion asks.
    """

    pos_str: str = "pos"
    quat_str: str = "quat"
    rgba_str: str = "rgba"
    type: mujoco.mjtGeom = mujoco.mjtGeom.mjGEOM_SPHERE

    @called_positionally
    def _post_convert(
        self, *, entity: Shape, entity_props: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        entity_props.update(
            {
                "type": self.type,
            }
        )
        is_visible = kwargs.get("visible", True)
        is_collidable = kwargs.get("collidable", True)
        if is_visible and is_collidable:
            entity_props["group"] = (
                GeomVisibilityAndCollisionType.VISIBLE_AND_COLLIDABLE_1
            )
        elif is_visible and not is_collidable:
            entity_props["contype"] = 0
            entity_props["conaffinity"] = 0
            entity_props["group"] = GeomVisibilityAndCollisionType.ONLY_VISIBLE
        elif not is_visible and is_collidable:
            entity_props["group"] = GeomVisibilityAndCollisionType.ONLY_COLLIDABLE
        return entity_props


@dataclass(kw_only=True)
class MujocoBoxConverter(MujocoGeomConverter, BoxConverter):
    """
    Converts a box to the properties of a MuJoCo box geom.
    """

    type: mujoco.mjtGeom = mujoco.mjtGeom.mjGEOM_BOX

    @called_positionally
    def _post_convert(
        self, *, entity: Box, entity_props: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        """
        :return: The geom's properties, with the half extents of the box as its size.
        """
        entity_props.update(
            MujocoGeomConverter._post_convert(
                self, entity=entity, entity_props=entity_props, **kwargs
            )
        )
        entity_props.update(
            {"size": [entity.scale.x / 2, entity.scale.y / 2, entity.scale.z / 2]}
        )
        return entity_props


@dataclass(kw_only=True)
class MujocoSphereConverter(MujocoGeomConverter, SphereConverter):
    """
    Converts a sphere to the properties of a MuJoCo sphere geom.
    """

    type: mujoco.mjtGeom = mujoco.mjtGeom.mjGEOM_SPHERE

    @called_positionally
    def _post_convert(
        self, *, entity: Sphere, entity_props: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        """
        :return: The geom's properties, with the radius of the sphere as its size.
        """
        entity_props.update(
            MujocoGeomConverter._post_convert(
                self, entity=entity, entity_props=entity_props, **kwargs
            )
        )
        entity_props.update({"size": [entity.radius, entity.radius, entity.radius]})
        return entity_props


@dataclass(kw_only=True)
class MujocoCylinderConverter(MujocoGeomConverter, CylinderConverter):
    """
    Converts a cylinder to the properties of a MuJoCo cylinder geom.
    """

    type: mujoco.mjtGeom = mujoco.mjtGeom.mjGEOM_CYLINDER

    @called_positionally
    def _post_convert(
        self, *, entity: Cylinder, entity_props: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        """
        :return: The geom's properties, with the radius and half the height of the
            cylinder as its size.
        """
        entity_props.update(
            MujocoGeomConverter._post_convert(
                self, entity=entity, entity_props=entity_props, **kwargs
            )
        )
        entity_props.update({"size": [entity.radius, entity.height / 2, 0.0]})
        return entity_props


@dataclass(kw_only=True)
class MujocoMeshConverter(MujocoGeomConverter, MeshConverter):
    """
    Converts a mesh to the properties of a MuJoCo mesh geom, with its texture file
    if it has one.
    """

    type: mujoco.mjtGeom = mujoco.mjtGeom.mjGEOM_MESH

    @called_positionally
    def _post_convert(
        self, *, entity: Mesh, entity_props: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        """
        :return: The geom's properties, with the mesh and the file of its texture, if
            it has one.
        """
        entity_props.update(
            MujocoGeomConverter._post_convert(
                self, entity=entity, entity_props=entity_props, **kwargs
            )
        )
        entity_props.update({"mesh": entity})
        if isinstance(entity.mesh.visual, TextureVisuals) and isinstance(
            entity.mesh.visual.material.name, str
        ):
            texture_file_path = self._resolve_texture_file_path(
                material=entity.mesh.visual.material,
                mesh_directory=str(entity.local_file.parent),
            )
            if texture_file_path is not None:
                entity_props["texture_file_path"] = texture_file_path
        return entity_props

    @staticmethod
    def _resolve_texture_file_path(*, material: Any, mesh_directory: str) -> str | None:
        """
        Resolves the on-disk file backing a mesh's texture.

        trimesh reports a texture path relative to the mesh file that references it, so
        every candidate is resolved against that mesh's directory rather than the process
        working directory. An already absolute candidate passes through unchanged.

        :param material: The trimesh material (``TextureVisuals.material``) to resolve.
        :param mesh_directory: Directory of the mesh file the material came from.
        :return: The texture's file path, or ``None`` if the material has no image at
            all (a flat colour with no texture) or a programmatically generated image
            with no backing file.
        """
        image = material.image
        if image is None:
            return None
        candidates = [material.name, image.info.get("file_path", "")]
        if isinstance(image, PIL.ImageFile.ImageFile):
            candidates.append(image.filename)
        for candidate in candidates:
            if not isinstance(candidate, str) or not candidate:
                continue
            resolved = os.path.join(mesh_directory, candidate)
            if os.path.isfile(resolved):
                return resolved
        return None


@dataclass(kw_only=True)
class MujocoJointConverter(ConnectionConverter, ABC):
    """
    Converts a connection to the properties of a MuJoCo joint of :attr:`type`.
    """

    pos_str: str = "pos"
    quat_str: str = "quat"
    type: mujoco.mjtJoint = mujoco.mjtJoint.mjJNT_HINGE
    armature_str: str = "armature"
    dry_friction_str: str = "frictionloss"
    damping_str: str = "damping"

    @called_positionally
    def _post_convert(
        self, *, entity: Connection, entity_props: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        entity_props["type"] = self.type
        return entity_props


@dataclass(kw_only=True)
class Mujoco1DOFJointConverter(MujocoJointConverter, Connection1DOFConverter):
    """
    Converts a connection with one degree of freedom to the properties of a MuJoCo
    joint along or about its axis, within its range.
    """

    axis_str: str = "axis"
    range_str: str = "range"


@dataclass(kw_only=True)
class MujocoScrewAxisJointConverter(
    Mujoco1DOFJointConverter, ConnectionScrewAxisConverter
):
    """
    Converts a screw axis connection to a MuJoCo hinge or slide joint, after how its
    screw axis behaves.
    """

    @called_positionally
    def _post_convert(
        self,
        *,
        entity: ScrewAxisConnection,
        entity_props: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        :raises ScrewJointUnsupportedByMujocoError: if the connection rotates and
            translates at once.
        """
        if entity.behaves_like_a_helical_connection:
            raise ScrewJointUnsupportedByMujocoError(connection_name=entity.name)
        entity_props = MujocoJointConverter._post_convert(
            self, entity=entity, entity_props=entity_props
        )
        # MuJoCo has no joint orientation, so the axis is turned into the child's frame.
        if not numpy.allclose(entity_props["quat"], [1.0, 0.0, 0.0, 0.0]):
            joint_axis = numpy.array(entity_props["axis"])
            R_joint = Rotation.from_quat(quat=entity_props["quat"], scalar_first=True)  # type: ignore
            entity_props["axis"] = R_joint.apply(joint_axis).tolist()
        del entity_props["quat"]
        if entity.behaves_like_a_prismatic_connection:
            entity_props["type"] = mujoco.mjtJoint.mjJNT_SLIDE
            return entity_props
        joint_range = entity_props.pop("range")
        if not any(limit is None for limit in joint_range):
            entity_props["range"] = joint_range
        return entity_props


@dataclass(kw_only=True)
class Mujoco6DOFJointConverter(MujocoJointConverter, Connection6DOFConverter):
    """
    Converts a connection with six degrees of freedom to the properties of a MuJoCo
    free joint.
    """

    type: mujoco.mjtJoint = mujoco.mjtJoint.mjJNT_FREE


@dataclass(kw_only=True)
class SimulatorElementNames(UniqueEntityNames):
    """
    Names one kind of simulator element, such as every body, unique among that kind.
    """

    def preferred_name(self, *, entity: WorldEntityWithID) -> str:
        return entity.name.name


@dataclass(kw_only=True)
class SimulatorModelNames:
    """
    The name every entity of a world is built into a simulator model under.

    Each kind of element has its own names, as the simulator only requires names to be
    unique among one kind.
    """

    _bodies: SimulatorElementNames = field(
        init=False, default_factory=SimulatorElementNames
    )
    """
    The names of the bodies, which bodies and regions both become.
    """

    _joints: SimulatorElementNames = field(
        init=False, default_factory=SimulatorElementNames
    )
    """
    The names of the joints, which connections become.
    """

    _actuators: SimulatorElementNames = field(
        init=False, default_factory=SimulatorElementNames
    )
    """
    The names of the actuators.
    """

    def element_name(
        self, *, entity: KinematicStructureEntity | Connection | Actuator
    ) -> str:
        """
        :param entity: An entity built into the model.
        :return: The name the entity is built into the model under, giving it one if
            it has none yet.
        """
        if isinstance(entity, Connection):
            return self._joints.assign(entity=entity)
        if isinstance(entity, Actuator):
            return self._actuators.assign(entity=entity)
        return self._bodies.assign(entity=entity)


ConnectionType = TypeVar("ConnectionType", bound=Connection)
"""
The type of connection a realisation realises.
"""


@dataclass(kw_only=True)
class MujocoConnectionJoints(Generic[ConnectionType], SubClassSafeGeneric, ABC):
    """
    How a connection is realised by the joints of a MuJoCo model: which joints it is
    built as, which values they start at, and which of them moves each of its degrees of
    freedom.

    A realisation binds the type of connection it realises; a subclass of that type is
    realised the same way unless a realisation for a more specific type exists. The
    builder looks up the realisation of a connection by the connection's type, so a new
    kind of connection is simulated by adding a subclass for it instead of changing the
    builder.
    """

    connection: ConnectionType
    """
    The connection realised.
    """

    world: World
    """
    The world the connection belongs to.
    """

    element_names: SimulatorModelNames
    """
    The name every entity of the world is built into the model under.
    """

    @classmethod
    def from_connection(
        cls,
        *,
        connection: Connection,
        world: World,
        element_names: SimulatorModelNames,
    ) -> MujocoConnectionJoints:
        """
        :param connection: A connection in the world.
        :param world: The world the connection belongs to.
        :param element_names: The name every entity of the world is built into the
            model under.
        :return: The realisation for the most specific type the connection is of.
        """
        return cls._realisation_for_type(connection_type=type(connection))(
            connection=connection, world=world, element_names=element_names
        )

    @classmethod
    @lru_cache(maxsize=None)
    def _realisation_for_type(
        cls, *, connection_type: type[Connection]
    ) -> type[MujocoConnectionJoints]:
        """
        :param connection_type: The type of a connection.
        :return: The realisation for the most specific type a connection of that type
            is of.
        """
        realisation_by_type = {}
        for realisation in recursive_subclasses(cls) + [cls]:
            try:
                realised_type = realisation.get_type_of_generic_parameter(
                    parameter=ConnectionType
                )
            except UnboundGenericParameter:
                continue
            realisation_by_type[realised_type] = realisation
        for base_type in connection_type.__mro__:
            if base_type in realisation_by_type:
                return realisation_by_type[base_type]
        raise NotImplementedError(
            f"No MuJoCo realisation found for connection type {connection_type}."
        )

    @abstractmethod
    def build(self, *, builder: MujocoBuilder) -> None:
        """
        Add the joints realising the connection to the model being built.

        :param builder: The builder whose model they are added to.
        """

    @abstractmethod
    def home_joint_positions(self) -> list[float]:
        """
        :return: The values the joints start at, in the order they are built in.
        """

    @abstractmethod
    def joint_name_of(self, *, degree_of_freedom: DegreeOfFreedom) -> str:
        """
        :param degree_of_freedom: One of the connection's degrees of freedom.
        :return: The name of the joint moving it.
        """

    def control_of(self, *, actuator: Actuator) -> float:
        """
        :param actuator: An actuator driving one of the connection's degrees of freedom.
        :return: The control input of the MuJoCo actuator realising it: by default the
            actuator's set point.
        """
        return actuator.set_point

    def own_actuator_controls(self) -> dict[str, float]:
        """
        :return: The control input of every MuJoCo actuator the realisation builds
            itself, beyond those realising the world's actuators, by its name; none by
            default.
        """
        return {}

    def measured_positions(
        self, *, simulator: MujocoSimulator
    ) -> dict[DegreeOfFreedom, float]:
        """
        :param simulator: The simulator running the model.
        :return: The position of each degree of freedom of the connection that the
            simulation measures beyond its joints' own, such as a drive's odometry; none
            by default.
        """
        return {}


@dataclass(kw_only=True)
class MujocoSingleJoint(MujocoConnectionJoints[ConnectionType]):
    """
    A connection built as the one joint :class:`MujocoJointConverter` converts it to,
    named after the connection.
    """

    def build(self, *, builder: MujocoBuilder) -> None:
        joint_props = MujocoJointConverter.convert(entity=self.connection)
        joint_name = self.element_names.element_name(entity=self.connection)
        joint_props["name"] = joint_name
        if "equality_joint" in joint_props:
            equality_joint = joint_props.pop("equality_joint")
            equality = builder.spec.add_equality()
            equality.type = mujoco.mjtEq.mjEQ_JOINT
            equality.objtype = mujoco.mjtObj.mjOBJ_JOINT
            equality.name1 = joint_name
            equality.name2 = self._mimicked_joint_name()
            coefficients = equality_joint["polynomial_coefficients"]
            data = numpy.array(equality.data)
            data[: len(coefficients)] = coefficients
            equality.data = data
        mujoco_joint = self.connection.get_simulator_property_of_type(
            property_type=MujocoJoint
        )
        if mujoco_joint is not None:
            joint_props["stiffness"] = (
                mujoco_joint.stiffness[0]
                if mujoco.mj_version() < 3007000
                else mujoco_joint.stiffness
            )
            joint_props["actfrcrange"] = mujoco_joint.actuator_force_range

        joint_spec = builder.body_spec_of(entity=self.connection.child).add_joint(
            **joint_props
        )
        if joint_spec is None:
            raise MujocoEntityNotFoundError(
                entity_name=joint_name,
                entity_type=mujoco.mjtObj.mjOBJ_JOINT,
                action="add",
            )

    def _mimicked_joint_name(self) -> str:
        """
        :return: The name of the joint of the connection that the degree of freedom
            this connection mimics is named after, or the name of the degree of freedom
            if no connection is.
        """
        degree_of_freedom = self.connection.raw_dof
        mimicked_connection = next(
            (
                other
                for other in self.world.connections
                if degree_of_freedom in other.dofs
                and other.name.name == degree_of_freedom.name.name
            ),
            None,
        )
        if mimicked_connection is None:
            return degree_of_freedom.name.name
        return self.element_names.element_name(entity=mimicked_connection)

    def home_joint_positions(self) -> list[float]:
        return [
            self.world.state[degree_of_freedom.id].position
            for degree_of_freedom in self.connection.active_dofs
            + self.connection.passive_dofs
        ]

    def joint_name_of(self, *, degree_of_freedom: DegreeOfFreedom) -> str:
        return self.element_names.element_name(entity=self.connection)


@dataclass(kw_only=True)
class MujocoConnectionJoint(MujocoSingleJoint[Connection]):
    """
    A connection no more specific realisation exists for, built as a single joint.
    """


@dataclass(kw_only=True)
class MujocoFreeJoint(MujocoSingleJoint[Connection6DoF]):
    """
    A 6DoF connection, built as a free joint.
    """

    def home_joint_positions(self) -> list[float]:
        # A free joint's DOF state is relative to the connection frame and stays at the
        # identity by default; the body's actual placement lives in
        # parent_T_connection_expression instead. Reading the raw DOF state here would
        # bake a zero pose into the keyframe regardless of where the body is actually
        # placed, so use the fully evaluated origin instead.
        (
            x,
            y,
            z,
            quaternion_x,
            quaternion_y,
            quaternion_z,
            quaternion_w,
        ) = self.connection.origin_as_position_quaternion().evaluate()[0]
        return [x, y, z, quaternion_w, quaternion_x, quaternion_y, quaternion_z]


@dataclass(kw_only=True)
class MujocoNoJoint(MujocoConnectionJoints[ConnectionType]):
    """
    A connection built as no joint at all: in MuJoCo, every body not connected to its
    parent by a joint is fixed to it.
    """

    def build(self, *, builder: MujocoBuilder) -> None:
        pass

    def home_joint_positions(self) -> list[float]:
        return []

    def joint_name_of(self, *, degree_of_freedom: DegreeOfFreedom) -> str:
        raise MujocoEntityNotFoundError(
            entity_name=degree_of_freedom.name.name,
            entity_type=mujoco.mjtObj.mjOBJ_JOINT,
        )


@dataclass(kw_only=True)
class MujocoFixedConnectionJoints(MujocoNoJoint[FixedConnection]):
    """
    A fixed connection, built as no joint at all.
    """


@dataclass(kw_only=True)
class DriveAxis:
    """
    One of the joints a wheeled drive's base moves across the floor with.
    """

    measured: DegreeOfFreedom
    """
    The degree of freedom the joint's position is measured as.
    """

    joint_type: mujoco.mjtJoint
    """
    The kind of joint.
    """

    direction: NDArray[numpy.float64]
    """
    The joint's axis in the drive's ``odom`` frame.
    """

    commanded: DegreeOfFreedom | None = None
    """
    The degree of freedom whose servo drives the joint; ``None`` where no servo of the
    world drives it.
    """


DriveType = TypeVar("DriveType", bound=WheeledDrive)
"""
The type of wheeled drive a realisation realises.
"""


@dataclass(kw_only=True)
class MujocoWheeledDriveJoints(MujocoConnectionJoints[DriveType], ABC):
    """
    A wheeled drive. If servos drive the degrees of freedom it is commanded with, it is
    built as a slide along x, a slide along y and a hinge about z, all in the drive's
    ``odom`` frame: the servos push its base across the floor at the commanded
    velocity, and the positions the joints reach are the drive's odometry. If its base
    walks on legs instead, see :class:`MujocoFloatingBase`, the base floats freely.
    Otherwise it is built as no joint at all and its base stays where it is built.

    The servoed joints hold the base at its height, so no floor can carry it; the bodies
    the drive carries do not collide with any :class:`Floor`, which would only drag them.
    """

    @classproperty
    @abstractmethod
    def kind(cls) -> str:
        """
        :return: What the drive's joints are named as, after the robot the drive moves
            and before the axis each joint moves along.
        """

    @property
    @abstractmethod
    def axes_when_servoed(self) -> list[DriveAxis]:
        """
        :return: The joints the base moves with, in the order they are built in, once
            servos drive it.
        """

    @property
    def servoed(self) -> bool:
        """
        :return: Whether servos drive every degree of freedom the drive is commanded
            with.
        """
        return {
            degree_of_freedom.id for degree_of_freedom in self.connection.active_dofs
        } <= self._actuated_degree_of_freedom_ids

    @property
    def _actuated_degree_of_freedom_ids(self) -> set[UUID]:
        """
        :return: The id of every degree of freedom of the world a servo drives.
        """
        return {
            degree_of_freedom.id
            for actuator in self.world.actuators
            for degree_of_freedom in actuator.dofs
        }

    @property
    def carried_bodies(self) -> list[Body]:
        """
        :return: The colliding bodies the drive holds at its base's height: the base
            and every body hanging from it through joints no servo drives, such as its
            wheels and casters.
        """
        actuated = self._actuated_degree_of_freedom_ids
        carried = []
        unvisited = [self.connection.child]
        while unvisited:
            entity = unvisited.pop()
            if isinstance(entity, Body) and entity.collision:
                carried.append(entity)
            unvisited += [
                child
                for child in entity.child_kinematic_structure_entities
                if not {
                    degree_of_freedom.id
                    for degree_of_freedom in child.parent_connection.dofs
                }
                & actuated
            ]
        return carried

    @property
    def axes(self) -> list[DriveAxis]:
        """
        :return: The joints the base moves with, in the order they are built in; none
            if the drive is not servoed.
        """
        return self.axes_when_servoed if self.servoed else []

    @property
    def walking_controller_type(self) -> type[WalkingController] | None:
        """
        :return: The controller the robot the drive carries walks with, see
            :attr:`~semantic_digital_twin.robots.robot_parts.MobileBase.walking_controller_type`;
            ``None`` if it does not walk.
        """
        for robot in self.world.get_semantic_annotations_by_type(
            semantic_annotation_type=HasMobileBase
        ):
            if robot.root is self.connection.child and robot.mobile_base is not None:
                return robot.mobile_base.walking_controller_type
        return None

    @property
    def floating_base(self) -> MujocoFloatingBase | None:
        """
        :return: The free joints the base floats on, if its robot walks, else ``None``.
        """
        if self.walking_controller_type is None:
            return None
        return MujocoFloatingBase(
            drive=self.connection, element_names=self.element_names
        )

    @abstractmethod
    def commanded_velocity(self) -> PlanarVelocity:
        """
        :return: The velocity the drive is commanded to move its base at, along and
            about the base's own axes.
        """

    def build(self, *, builder: MujocoBuilder) -> None:
        floating_base = self.floating_base
        if floating_base is not None:
            floating_base.build(builder=builder)
            return
        axes = self.axes
        if not axes:
            return
        child_body_spec = builder.body_spec_of(entity=self.connection.child)
        child_T_connection = (
            HomogeneousTransformationMatrix3Dimensional.invert_numeric_matrix(
                f1_T_f2=self.connection.connection_T_child_expression.to_np()
            )
        )
        for axis in axes:
            child_body_spec.add_joint(
                name=self.joint_name_of(degree_of_freedom=axis.measured),
                type=axis.joint_type,
                axis=(child_T_connection[:3, :3] @ axis.direction).tolist(),
                pos=child_T_connection[:3, 3].tolist(),
            )
        carried_bodies = self.carried_bodies
        for floor in self.world.get_semantic_annotations_by_type(
            semantic_annotation_type=Floor
        ):
            for body in carried_bodies:
                builder.exclude_contact(body_a=body, body_b=floor.root)

    def home_joint_positions(self) -> list[float]:
        floating_base = self.floating_base
        if floating_base is not None:
            return floating_base.home_joint_positions(state=self.world.state)
        return [self.world.state[axis.measured.id].position for axis in self.axes]

    def joint_name_of(self, *, degree_of_freedom: DegreeOfFreedom) -> str:
        """
        :param degree_of_freedom: A degree of freedom the drive is commanded with or
            measured as.
        :return: The name of the joint it belongs to, after the robot the drive moves
            and the axis the joint moves along.
        """
        for axis in self.axes:
            if degree_of_freedom in (axis.commanded, axis.measured):
                robot_name = self.connection.name.prefix or self.connection.name.name
                return f"{robot_name}_{self.kind}_{axis.measured.name.name}"
        raise MujocoEntityNotFoundError(
            entity_name=degree_of_freedom.name.name,
            entity_type=mujoco.mjtObj.mjOBJ_JOINT,
        )

    def measured_positions(
        self, *, simulator: MujocoSimulator
    ) -> dict[DegreeOfFreedom, float]:
        """
        :param simulator: The simulator running the model.
        :return: The drive's odometry: the x, y and yaw its joints have reached.
        """
        floating_base = self.floating_base
        if floating_base is not None:
            return floating_base.measured_positions(simulator=simulator)
        model = simulator._mj_model
        measured_positions = {}
        for axis in self.axes:
            joint_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                self.joint_name_of(degree_of_freedom=axis.measured),
            )
            if joint_id == -1:
                continue
            measured_positions[axis.measured] = float(
                simulator._mj_data.qpos[model.jnt_qposadr[joint_id]]
            )
        return measured_positions

    def _in_odom(
        self, *, base_velocity: NDArray[numpy.float64]
    ) -> NDArray[numpy.float64]:
        """
        :param base_velocity: A velocity along the base's x and y.
        :return: The same velocity along the x and the y of the drive's ``odom``, turned
            by the drive's yaw, as the drive's ``update_state`` turns it.
        """
        yaw = self.world.state[self.connection.yaw.id].position
        odom_R_base = numpy.array(
            [[numpy.cos(yaw), -numpy.sin(yaw)], [numpy.sin(yaw), numpy.cos(yaw)]]
        )
        return odom_R_base @ base_velocity


@dataclass(kw_only=True)
class MujocoOmniDriveJoints(MujocoWheeledDriveJoints[OmniDrive]):
    """
    An omnidirectional drive, whose servos drive its velocities along the base's x and
    y and its yaw.
    """

    @classproperty
    def kind(cls) -> str:
        return "omni_drive"

    def commanded_velocity(self) -> PlanarVelocity:
        state = self.world.state
        return PlanarVelocity(
            forward=state[self.connection.x_velocity.id].velocity,
            sideways=state[self.connection.y_velocity.id].velocity,
            turn=state[self.connection.yaw.id].velocity,
        )

    @property
    def axes_when_servoed(self) -> list[DriveAxis]:
        drive = self.connection
        return [
            DriveAxis(
                measured=drive.x,
                joint_type=mujoco.mjtJoint.mjJNT_SLIDE,
                direction=numpy.array([1.0, 0.0, 0.0]),
                commanded=drive.x_velocity,
            ),
            DriveAxis(
                measured=drive.y,
                joint_type=mujoco.mjtJoint.mjJNT_SLIDE,
                direction=numpy.array([0.0, 1.0, 0.0]),
                commanded=drive.y_velocity,
            ),
            DriveAxis(
                measured=drive.yaw,
                joint_type=mujoco.mjtJoint.mjJNT_HINGE,
                direction=numpy.array([0.0, 0.0, 1.0]),
                commanded=drive.yaw,
            ),
        ]

    def control_of(self, *, actuator: Actuator) -> float:
        """
        The drive is commanded with velocities in the frame of its base, while the
        slides move along the axes of its ``odom``, so the commanded translational
        velocity is turned by the drive's yaw.

        :param actuator: An actuator driving one of the drive's degrees of freedom.
        :return: The velocity the joint it reaches is commanded to.
        """
        drive = self.connection
        [degree_of_freedom] = actuator.dofs
        if degree_of_freedom not in (drive.x_velocity, drive.y_velocity):
            return super().control_of(actuator=actuator)
        state = self.world.state
        odom_velocity = self._in_odom(
            base_velocity=numpy.array(
                [
                    state[drive.x_velocity.id].velocity,
                    state[drive.y_velocity.id].velocity,
                ]
            )
        )
        return float(odom_velocity[0 if degree_of_freedom == drive.x_velocity else 1])


@dataclass(kw_only=True)
class MujocoDifferentialDriveJoints(MujocoWheeledDriveJoints[DifferentialDrive]):
    """
    A differential drive, whose servos drive its velocity along the base's x and its
    yaw.

    The base only moves along its own x, which in ``odom`` takes both slides, so the
    slide along y gets a velocity servo of its own, with the gains of the servo of the
    forward velocity.
    """

    @classproperty
    def kind(cls) -> str:
        return "differential_drive"

    def commanded_velocity(self) -> PlanarVelocity:
        state = self.world.state
        return PlanarVelocity(
            forward=state[self.connection.x_velocity.id].velocity,
            turn=state[self.connection.yaw.id].velocity,
        )

    @property
    def axes_when_servoed(self) -> list[DriveAxis]:
        drive = self.connection
        return [
            DriveAxis(
                measured=drive.x,
                joint_type=mujoco.mjtJoint.mjJNT_SLIDE,
                direction=numpy.array([1.0, 0.0, 0.0]),
                commanded=drive.x_velocity,
            ),
            DriveAxis(
                measured=drive.y,
                joint_type=mujoco.mjtJoint.mjJNT_SLIDE,
                direction=numpy.array([0.0, 1.0, 0.0]),
            ),
            DriveAxis(
                measured=drive.yaw,
                joint_type=mujoco.mjtJoint.mjJNT_HINGE,
                direction=numpy.array([0.0, 0.0, 1.0]),
                commanded=drive.yaw,
            ),
        ]

    @property
    def sideways_servo_name(self) -> str:
        """
        :return: The name of the servo of the slide along y.
        """
        return f"{self.joint_name_of(degree_of_freedom=self.connection.y)}_servo"

    @property
    def _forward_velocity_in_odom(self) -> NDArray[numpy.float64]:
        """
        :return: The velocity the drive is commanded to along its base's x, along the
            x and the y of its ``odom``.
        """
        forward_velocity = self.world.state[self.connection.x_velocity.id].velocity
        return self._in_odom(base_velocity=numpy.array([forward_velocity, 0.0]))

    def build(self, *, builder: MujocoBuilder) -> None:
        """
        Like :meth:`MujocoWheeledDriveJoints.build`; when servoed, the forward velocity
        actuator also gets a servo on the slide along y, named :attr:`sideways_servo_name`,
        for the part of the forward velocity along the y of ``odom``.
        """
        super().build(builder=builder)
        if not self.servoed:
            return
        [forward_servo] = [
            actuator
            for actuator in self.world.actuators
            if self.connection.x_velocity in actuator.dofs
        ]
        builder.build_actuator_on_joint(
            actuator=forward_servo,
            name=self.sideways_servo_name,
            joint_name=self.joint_name_of(degree_of_freedom=self.connection.y),
        )

    def control_of(self, *, actuator: Actuator) -> float:
        """
        The forward velocity is commanded along the base's x, while the slide moves
        along the x of its ``odom``, so it is turned by the drive's yaw.

        :param actuator: An actuator driving one of the drive's degrees of freedom.
        :return: The velocity the joint it reaches is commanded to.
        """
        drive = self.connection
        [degree_of_freedom] = actuator.dofs
        if degree_of_freedom != drive.x_velocity:
            return super().control_of(actuator=actuator)
        return float(self._forward_velocity_in_odom[0])

    def own_actuator_controls(self) -> dict[str, float]:
        """
        :return: The velocity the slide along y is commanded to: the forward velocity,
            turned by the drive's yaw.
        """
        if not self.servoed:
            return {}
        return {self.sideways_servo_name: float(self._forward_velocity_in_odom[1])}


# %% a base that walks on legs


class FloatingBaseJoint(StrEnum):
    """
    The joints a walking robot's base floats on, named after what each one moves.
    """

    X = "x"
    """
    The slide along the ``odom``'s x-axis.
    """

    Y = "y"
    """
    The slide along the ``odom``'s y-axis.
    """

    HEIGHT = "z"
    """
    The slide along the ``odom``'s z-axis.
    """

    ORIENTATION = "orientation"
    """
    The ball joint turning the base about every axis.
    """


@dataclass(kw_only=True)
class MujocoFloatingBase:
    """
    The base of a robot that walks on legs, built as three slides along the axes of its
    drive's ``odom`` and a ball joint, so it moves as the legs push it. Where the joints
    stand is the drive's odometry: the x, y and yaw the base reached, and the roll and
    pitch its inertial unit measures.
    """

    drive: WheeledDrive
    """
    The drive whose base floats.
    """

    element_names: SimulatorModelNames
    """
    The name every entity of the world is built into the model under.
    """

    @property
    def robot_name(self) -> str:
        """
        :return: The name of the robot the drive carries, which the model's names of the
            base's joints and hold start with.
        """
        return self.drive.name.prefix or self.drive.name.name

    def joint_name(self, *, joint: FloatingBaseJoint) -> str:
        """
        :param joint: One of the joints the base floats on.
        :return: Its name in the model, after the robot the drive carries.
        """
        return f"{self.robot_name}_floating_base_{joint}"

    def joint_id(self, *, model: mujoco.MjModel, joint: FloatingBaseJoint) -> int:
        """
        :param model: The model the base is built into.
        :param joint: One of the joints the base floats on.
        :return: The joint's identifier in `model`.
        """
        return mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, self.joint_name(joint=joint)
        )

    @property
    def hold_name(self) -> str:
        """
        :return: The name of the motion capture body and of the weld to it that hold the
            base where it stands, see :class:`MujocoWalking`.
        """
        return f"{self.robot_name}_floating_base_hold"

    @property
    def child_R_connection(self) -> NDArray[numpy.float64]:
        """
        :return: The rotation from the drive's frame into the frame of the body it
            carries, in which the joints' axes are given.
        """
        return HomogeneousTransformationMatrix3Dimensional.invert_numeric_matrix(
            f1_T_f2=self.drive.connection_T_child_expression.to_np()
        )[:3, :3]

    def build(self, *, builder: MujocoBuilder) -> None:
        """
        Add the joints to the body the drive carries, and a weld to a motion capture
        body that holds the base where it stands once activated.

        :param builder: The builder whose model they are added to.
        """
        child_body_spec = builder.body_spec_of(entity=self.drive.child)
        child_T_connection = (
            HomogeneousTransformationMatrix3Dimensional.invert_numeric_matrix(
                f1_T_f2=self.drive.connection_T_child_expression.to_np()
            )
        )
        position = child_T_connection[:3, 3].tolist()
        for joint, direction in (
            (FloatingBaseJoint.X, [1.0, 0.0, 0.0]),
            (FloatingBaseJoint.Y, [0.0, 1.0, 0.0]),
            (FloatingBaseJoint.HEIGHT, [0.0, 0.0, 1.0]),
        ):
            child_body_spec.add_joint(
                name=self.joint_name(joint=joint),
                type=mujoco.mjtJoint.mjJNT_SLIDE,
                axis=(child_T_connection[:3, :3] @ direction).tolist(),
                pos=position,
            )
        child_body_spec.add_joint(
            name=self.joint_name(joint=FloatingBaseJoint.ORIENTATION),
            type=mujoco.mjtJoint.mjJNT_BALL,
            pos=position,
        )
        builder.spec.worldbody.add_body(name=self.hold_name, mocap=True)
        builder.spec.add_equality(
            name=self.hold_name,
            type=mujoco.mjtEq.mjEQ_WELD,
            objtype=mujoco.mjtObj.mjOBJ_BODY,
            name1=child_body_spec.name,
            name2=self.hold_name,
            data=self.weld_data,
            active=False,
            solref=self.hold_stiffness,
            solimp=self.hold_impedance,
        )

    @classproperty
    def weld_data(cls) -> list[float]:
        """
        :return: The data of the weld holding the base, as long as MuJoCo keeps an
            equality's data: no anchor, no offset, the identity orientation and a
            torque scale of one, the rest left zero.
        """
        data = [0.0] * mujoco.mjNEQDATA
        data[6] = 1.0
        data[10] = 1.0
        return data

    @classproperty
    def hold_stiffness(cls) -> list[float]:
        """
        :return: The weld's time constant, in seconds, and damping ratio, as MuJoCo's
            ``solref``: as stiff as a 1 ms step resolves, so a held base barely sags or
            tilts while the arms work.
        """
        return [0.002, 1.0]

    @classproperty
    def hold_impedance(cls) -> list[float]:
        """
        :return: The weld's impedance, as MuJoCo's ``solimp``: close to rigid however
            far the weld is pulled.
        """
        return [0.99, 0.999, 0.001, 0.5, 2.0]

    def home_joint_positions(self, *, state: WorldState) -> list[float]:
        """
        :param state: The state of the world the drive belongs to.
        :return: The values the joints start at: the drive's x and y, no height, and its
            yaw as a quaternion in the frame of the body it carries.
        """
        yaw = state[self.drive.yaw.id].position
        axis = self.child_R_connection @ numpy.array([0.0, 0.0, 1.0])
        return [
            state[self.drive.x.id].position,
            state[self.drive.y.id].position,
            0.0,
            float(numpy.cos(yaw / 2)),
            *(numpy.sin(yaw / 2) * axis).tolist(),
        ]

    def measured_positions(
        self, *, simulator: MujocoSimulator
    ) -> dict[DegreeOfFreedom, float]:
        """
        :param simulator: The simulator running the model.
        :return: The drive's odometry: the x and y the base reached, the yaw it turned
            to about the ``odom``'s z-axis, and the roll and pitch it leans by.
        """
        model, data = simulator._mj_model, simulator._mj_data
        addresses = {
            joint: model.jnt_qposadr[self.joint_id(model=model, joint=joint)]
            for joint in FloatingBaseJoint
        }
        orientation_address = addresses[FloatingBaseJoint.ORIENTATION]
        child_R_turned = Rotation.from_quat(
            data.qpos[orientation_address : orientation_address + 4],
            scalar_first=True,
        ).as_matrix()
        connection_R_turned = (
            self.child_R_connection.T @ child_R_turned @ self.child_R_connection
        )
        return {
            self.drive.x: float(data.qpos[addresses[FloatingBaseJoint.X]]),
            self.drive.y: float(data.qpos[addresses[FloatingBaseJoint.Y]]),
            self.drive.yaw: float(
                numpy.arctan2(connection_R_turned[1, 0], connection_R_turned[0, 0])
            ),
            self.drive.pitch: float(numpy.arcsin(-connection_R_turned[2, 0])),
            self.drive.roll: float(
                numpy.arctan2(connection_R_turned[2, 1], connection_R_turned[2, 2])
            ),
        }


@dataclass(kw_only=True)
class MujocoWalking:
    """
    A robot walking in a stepped simulation at the drive's commanded velocity: the
    servos of the joints its :class:`WalkingController` drives get its answer once every
    control period. The :attr:`mode` may instead hold the base welded where it stands, a
    simulation shortcut, see :class:`~semantic_digital_twin.robots.walking.PhysicalBaseMode`.
    """

    controller: WalkingController
    """
    The robot's walking controller.
    """

    drive: MujocoWheeledDriveJoints
    """
    The realisation of the drive whose base walks.
    """

    simulator: MujocoSimulator
    """
    The simulator running the model.
    """

    mode: PhysicalBaseMode = PhysicalBaseMode.WALKING
    """
    Whether the base walks all the time, walks and is then held, or is always held.
    """

    walking_share: float = 0.5
    """
    The share of the controller's slowest pace, along the floor or about the vertical,
    from which a command counts as walking rather than standing.
    """

    floor_clearance: float = 0.005
    """
    How far, in metres, a held base is lifted clear of whatever the robot stands on,
    so the world never sees the soles reach into it.
    """

    standstill_speed: float = 0.03
    """
    The speed across the floor, in metres per second, below which the base stands still.
    """

    standstill_turn: float = 0.1
    """
    The turning speed, in radians per second, below which the base stands still.
    """

    standstill_duration: float = 0.3
    """
    How long, in seconds of simulated time, the base has to stand still to be held.
    """

    standstill_time_limit: float = 3.0
    """
    How long, in seconds of simulated time, a base is waited for to stand still before
    it is held anyway.
    """

    landing_duration: float = 0.3
    """
    How long, in seconds of simulated time, a released base is lowered back by the lift
    it was held at before it is let go.
    """

    next_control_time: float = field(init=False, default=0.0)
    """
    The simulated time, in seconds, at which the controller is asked next.
    """

    held: bool = field(init=False, default=False)
    """
    Whether the base is held where it stands.
    """

    held_lift: float = field(init=False, default=0.0)
    """
    How far, in metres, the held base was lifted clear of what the robot stands on.
    """

    landing_since: float | None = field(init=False, default=None)
    """
    The simulated time since which a released base is lowered back onto its legs, None
    while it is not.
    """

    still_since: float | None = field(init=False, default=None)
    """
    The simulated time since which the base stands still, None while it moves.
    """

    waiting_since: float | None = field(init=False, default=None)
    """
    The simulated time the base was first waited for to stand still, None while it is
    not waited for.
    """

    localization_when_built: NDArray[numpy.float64] = field(init=False)
    """
    The pose of the drive's odometry relative to its parent when the model was built,
    where the model keeps it.
    """

    def __post_init__(self) -> None:
        """
        Keeps where the model holds the drive's odometry, as
        :attr:`localization_when_built`.
        """
        localization = self.drive.connection.parent.parent_connection
        self.localization_when_built = (
            numpy.eye(4)
            if localization is None
            else localization.parent_T_connection_expression.to_np()
        )

    @property
    def floating_base(self) -> MujocoFloatingBase:
        """
        :return: The joints the base floats on.
        """
        return MujocoFloatingBase(
            drive=self.drive.connection, element_names=self.drive.element_names
        )

    @property
    def driven_actuator_names(self) -> dict[str, str]:
        """
        :return: The name of the actuator of every joint the controller drives, by the
            joint's name.
        """
        world = self.drive.world
        names = {}
        for joint_name in self.controller.driven_joint_names:
            [degree_of_freedom] = world.get_connection_by_name(
                name=joint_name
            ).active_dofs
            [actuator] = [
                actuator
                for actuator in world.actuators
                if degree_of_freedom in actuator.dofs
            ]
            names[joint_name] = self.drive.element_names.element_name(entity=actuator)
        return names

    @property
    def driven_actuator_ids(self) -> dict[str, int]:
        """
        :return: The model's identifier of the actuator of every joint the controller
            drives, by the joint's name.
        """
        model = self.simulator._mj_model
        return {
            joint_name: mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_name
            )
            for joint_name, actuator_name in self.driven_actuator_names.items()
        }

    @property
    def base_body_id(self) -> int:
        """
        :return: The model's identifier of the body the drive carries.
        """
        return mujoco.mj_name2id(
            self.simulator._mj_model,
            mujoco.mjtObj.mjOBJ_BODY,
            self.drive.element_names.element_name(entity=self.drive.connection.child),
        )

    def joint_address(self, *, joint_name: str) -> tuple[int, int]:
        """
        :param joint_name: The name of a joint of the robot.
        :return: Where the joint's position and velocity are in the simulation's state.
        """
        model = self.simulator._mj_model
        joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            self.drive.element_names.element_name(
                entity=self.drive.world.get_connection_by_name(name=joint_name)
            ),
        )
        return int(model.jnt_qposadr[joint_id]), int(model.jnt_dofadr[joint_id])

    def stand(self) -> None:
        """
        Put the driven joints in the controller's standing posture and drive them to
        hold it, and let the controller start afresh now.
        """
        model, data = self.simulator._mj_model, self.simulator._mj_data
        actuator_ids = self.driven_actuator_ids
        for joint_name, position in self.controller.standing_posture.items():
            position_address, _ = self.joint_address(joint_name=joint_name)
            data.qpos[position_address] = position
            data.ctrl[actuator_ids[joint_name]] = position
        mujoco.mj_forward(model, data)
        self.controller.reset()
        self.next_control_time = float(data.time)

    def senses(self) -> WalkingSenses:
        """
        :return: What the robot senses now, at the state the physics last reached: its
            base's inertial unit, and the joints its controller observes.
        """
        model, data = self.simulator._mj_model, self.simulator._mj_data
        base_id = self.base_body_id
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        velocity = numpy.zeros(6)
        mujoco.mj_objectVelocity(
            model, data, mujoco.mjtObj.mjOBJ_XBODY, base_id, velocity, 1
        )
        world_R_base = data.xmat[base_id].reshape(3, 3)
        positions, velocities = {}, {}
        for joint_name in self.controller.observed_joint_names:
            position_address, velocity_address = self.joint_address(
                joint_name=joint_name
            )
            positions[joint_name] = float(data.qpos[position_address])
            velocities[joint_name] = float(data.qvel[velocity_address])
        return WalkingSenses(
            angular_velocity=velocity[:3].copy(),
            gravity_direction=world_R_base.T @ numpy.array([0.0, 0.0, -1.0]),
            joint_positions=positions,
            joint_velocities=velocities,
        )

    def control_when_due(self) -> None:
        """
        Ask the controller what the legs should do and give the servos its answer, once
        a control period passed since it was last asked. A held base is released first
        when commanded to walk and its :attr:`mode` lets it, and is not asked while held;
        one held after walking stands while commanded slower than its controller walks.
        """
        model, data = self.simulator._mj_model, self.simulator._mj_data
        if self.landing_since is not None:
            self._lower_onto_the_legs()
            return
        if data.time + model.opt.timestep / 2 < self.next_control_time:
            return
        command = self.drive.commanded_velocity()
        if self.mode is PhysicalBaseMode.WALK_THEN_FIX:
            walks = self.walks_at(command=command)
            if self.held and walks:
                self.release()
                return
            if not walks:
                command = PlanarVelocity()
        if self.held:
            self.next_control_time += self.controller.control_period
            return
        targets = self.controller.leg_targets(senses=self.senses(), command=command)
        for joint_name, actuator_id in self.driven_actuator_ids.items():
            data.ctrl[actuator_id] = targets[joint_name]
        self.next_control_time += self.controller.control_period

    def walks_at(self, *, command: PlanarVelocity) -> bool:
        """
        :param command: A velocity the base is commanded to walk at.
        :return: Whether it reaches :attr:`walking_share` of the controller's slowest
            pace along the floor or about the vertical.
        """
        pace = self.controller.pace
        return (
            numpy.hypot(command.forward, command.sideways)
            >= self.walking_share * pace.slowest_speed
            or abs(command.turn) >= self.walking_share * pace.slowest_turn
        )

    def hold(self) -> None:
        """
        Weld the base to the world where it stands now, lifted :attr:`floor_clearance`
        clear of whatever the robot stands on, and hold the legs the controller
        drives where they are; let the world take over the height the base is held at,
        which its drive does not carry.

        :raises UnrepresentableHeightOfAHeldBaseError: If the base stands at another
            height than it was built at and its odometry is not localized by a fixed
            connection the height can be written into.
        """
        model, data = self.simulator._mj_model, self.simulator._mj_data
        mujoco.mj_forward(model, data)
        self._weld_the_base_lifted_clear()
        if self.mode is not PhysicalBaseMode.FIXED:
            for joint_name, actuator_id in self.driven_actuator_ids.items():
                position_address, _ = self.joint_address(joint_name=joint_name)
                data.ctrl[actuator_id] = data.qpos[position_address]
        mujoco.mj_forward(model, data)
        self.held = True
        self.still_since = None
        self.waiting_since = None
        self._localize_the_odometry_at_the_held_height()
        logger.info(
            "Holding the pelvis of %s where it stands (a simulation shortcut).",
            self.floating_base.robot_name,
        )

    def _weld_the_base_lifted_clear(self) -> None:
        """
        Lift the base :attr:`floor_clearance` clear of whatever the robot stands on,
        weld it to the world there and stop the joints it floats on.
        """
        model, data = self.simulator._mj_model, self.simulator._mj_data
        floating_base = self.floating_base
        base_id = self.base_body_id
        hold_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, floating_base.hold_name
        )
        height_address = model.jnt_qposadr[
            floating_base.joint_id(model=model, joint=FloatingBaseJoint.HEIGHT)
        ]
        self.held_lift = self._lift_clear_of_the_surroundings(base_id=base_id)
        data.qpos[height_address] += self.held_lift
        mujoco.mj_kinematics(model, data)
        data.mocap_pos[model.body_mocapid[hold_id]] = data.xpos[base_id]
        data.mocap_quat[model.body_mocapid[hold_id]] = data.xquat[base_id]
        data.eq_active[
            mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_EQUALITY, floating_base.hold_name
            )
        ] = True
        for joint in FloatingBaseJoint:
            velocity_address = model.jnt_dofadr[
                floating_base.joint_id(model=model, joint=joint)
            ]
            width = 3 if joint is FloatingBaseJoint.ORIENTATION else 1
            data.qvel[velocity_address : velocity_address + width] = 0.0

    def _lift_clear_of_the_surroundings(self, *, base_id: int) -> float:
        """
        :param base_id: The model's identifier of the body the drive carries.
        :return: How far, in metres, the robot has to rise for its closest contact with
            a body not of the robot to stand :attr:`floor_clearance` clear of it, at the
            state the physics last reached; nothing without such a contact.
        """
        model, data = self.simulator._mj_model, self.simulator._mj_data
        robot_bodies = {
            body
            for body in range(model.nbody)
            if self._is_in_the_branch_of(body=body, root=base_id)
        }
        distances = [
            float(contact.dist)
            for contact in data.contact[: data.ncon]
            if (model.geom_bodyid[contact.geom1] in robot_bodies)
            != (model.geom_bodyid[contact.geom2] in robot_bodies)
        ]
        if not distances:
            return 0.0
        return max(0.0, self.floor_clearance - min(distances))

    def _is_in_the_branch_of(self, *, body: int, root: int) -> bool:
        """
        :param body: A body of the model.
        :param root: Another body of the model.
        :return: Whether `body` is `root` or below it.
        """
        parents = self.simulator._mj_model.body_parentid
        while body != root and body != 0:
            body = parents[body]
        return body == root

    def _localize_the_odometry_at_the_held_height(self) -> None:
        """
        Raise or lower the drive's odometry in the world by as far as the base is held
        above or below the height it was built at.
        """
        model, data = self.simulator._mj_model, self.simulator._mj_data
        height_address = model.jnt_qposadr[
            self.floating_base.joint_id(model=model, joint=FloatingBaseJoint.HEIGHT)
        ]
        self._localize_the_odometry(
            parent_T_odometry=self.localization_when_built
            @ HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                z=float(data.qpos[height_address])
            ).to_np()
        )

    def _localize_the_odometry(
        self, *, parent_T_odometry: NDArray[numpy.float64]
    ) -> None:
        """
        :param parent_T_odometry: Where the drive's odometry is to stand in the world,
            relative to its parent.
        :raises UnrepresentableHeightOfAHeldBaseError: If it has to move and is not
            localized by a fixed connection.
        """
        localization = self.drive.connection.parent.parent_connection
        if localization is not None and numpy.allclose(
            localization.parent_T_connection_expression.to_np(),
            parent_T_odometry,
            atol=1e-6,
        ):
            return
        if not isinstance(localization, FixedConnection):
            raise UnrepresentableHeightOfAHeldBaseError(
                robot_name=self.floating_base.robot_name
            )
        with self.drive.world.modify_world():
            localization.update_parent_T_connection(
                parent_T_connection=HomogeneousTransformationMatrix3Dimensional(
                    parent_T_odometry, reference_frame=localization.parent
                )
            )

    def release(self) -> None:
        """
        Let go of the base held by :meth:`hold`: it is lowered back by the lift it was
        held at over :attr:`landing_duration`, then its controller balances it on its
        legs again, going on from what it remembered when the base was held. While it
        walks, the world assumes the height the base was built at again.
        """
        data = self.simulator._mj_data
        self.landing_since = float(data.time)
        self.held = False
        self._localize_the_odometry(parent_T_odometry=self.localization_when_built)
        logger.info(
            "Releasing the pelvis of %s to walk.", self.floating_base.robot_name
        )

    def _lower_onto_the_legs(self) -> None:
        """
        Lower the weld holding a released base by the share of its lift the landing has
        come to, and let go of the base once the landing is over.
        """
        model, data = self.simulator._mj_model, self.simulator._mj_data
        hold_name = self.floating_base.hold_name
        mocap = model.body_mocapid[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, hold_name)
        ]
        step = self.held_lift * model.opt.timestep / self.landing_duration
        data.mocap_pos[mocap][2] -= step
        if data.time - self.landing_since < self.landing_duration:
            return
        data.eq_active[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, hold_name)
        ] = False
        self.landing_since = None
        self.next_control_time = float(data.time)

    def hold_when_still(self) -> bool:
        """
        Hold the base once it has stood still for :attr:`standstill_duration`, or once
        it was waited for longer than :attr:`standstill_time_limit`.

        :return: Whether the base is held.
        """
        if self.held:
            return True
        model, data = self.simulator._mj_model, self.simulator._mj_data
        now = float(data.time)
        if self.waiting_since is None:
            self.waiting_since = now
        velocity = numpy.zeros(6)
        mujoco.mj_objectVelocity(
            model, data, mujoco.mjtObj.mjOBJ_BODY, self.base_body_id, velocity, 0
        )
        still = (
            numpy.linalg.norm(velocity[3:5]) < self.standstill_speed
            and abs(velocity[2]) < self.standstill_turn
        )
        if not still:
            self.still_since = None
        elif self.still_since is None:
            self.still_since = now
        if (
            self.still_since is not None
            and now - self.still_since >= self.standstill_duration
        ):
            self.hold()
        elif now - self.waiting_since >= self.standstill_time_limit:
            logger.warning(
                "The pelvis of %s did not stand still within %s s; holding it anyway.",
                self.floating_base.robot_name,
                self.standstill_time_limit,
            )
            self.hold()
        return self.held


@dataclass(kw_only=True)
class MujocoActuatorConverter(ActuatorConverter, ABC):
    """
    Base of the converters that turn an actuator into the properties of a MuJoCo
    actuator.
    """

    entity_type: ClassVar[type[Actuator]] = Actuator


@dataclass(kw_only=True)
class MujocoGeneralActuatorConverter(MujocoActuatorConverter, ActuatorConverter):
    """
    Converts an actuator to the properties of the MuJoCo actuator its
    :class:`MujocoActuator` simulator property describes.
    """

    @called_positionally
    def _post_convert(
        self, *, entity: Actuator, entity_props: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        mujoco_actuator = entity.get_simulator_property_of_type(
            property_type=MujocoActuator
        )
        if mujoco_actuator is not None:
            entity_props.update(mujoco_actuator.to_dict())
        return entity_props


@dataclass(kw_only=True)
class MujocoPositionServoConverter(MujocoActuatorConverter):
    """
    Converts a position servo to the properties of the MuJoCo actuator realising it
    (see :meth:`MujocoActuator.create_servo`).
    """

    entity_type: ClassVar[type[PositionServo]] = PositionServo

    @called_positionally
    def _post_convert(
        self, *, entity: PositionServo, entity_props: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        entity_props.update(MujocoActuator.create_servo(servo=entity).to_dict())
        return entity_props


@dataclass(kw_only=True)
class MujocoVelocityServoConverter(MujocoActuatorConverter):
    """
    Converts a velocity servo to the properties of the MuJoCo actuator realising it
    (see :meth:`MujocoActuator.create_velocity_servo`).
    """

    entity_type: ClassVar[type[VelocityServo]] = VelocityServo

    @called_positionally
    def _post_convert(
        self, *, entity: VelocityServo, entity_props: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        entity_props.update(
            MujocoActuator.create_velocity_servo(servo=entity).to_dict()
        )
        return entity_props


@dataclass(kw_only=True)
class MujocoCameraConverter(CameraConverter, ABC):
    """
    Converts a camera to the properties of a MuJoCo camera.
    """

    entity_type: ClassVar[type[MujocoCamera]] = MujocoCamera

    @called_positionally
    def _post_convert(
        self, *, entity: MujocoCamera, entity_props: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        entity_props["mode"] = entity.mode
        if mujoco.mj_version() >= 3005000:
            entity_props["proj"] = (
                mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC
                if entity.orthographic
                else mujoco.mjtProjection.mjPROJ_PERSPECTIVE
            )
        else:
            entity_props["orthographic"] = entity.orthographic
        entity_props["fovy"] = entity.fovy
        entity_props["resolution"] = entity.resolution
        entity_props["focal_length"] = entity.focal_length
        entity_props["focal_pixel"] = entity.focal_pixel
        entity_props["principal_length"] = entity.principal_length
        entity_props["principal_pixel"] = entity.principal_pixel
        entity_props["sensor_size"] = entity.sensor_size
        entity_props["ipd"] = entity.inter_pupilary_distance
        entity_props["pos"] = entity.position
        entity_props["quat"] = entity.quaternion
        return entity_props


@dataclass(kw_only=True)
class MujocoLightConverter(LightConverter, ABC):
    """
    Converts a light to the properties of a MuJoCo light.
    """

    entity_type: ClassVar[type[MujocoLight]] = MujocoLight

    @called_positionally
    def _post_convert(
        self, *, entity: MujocoLight, entity_props: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        entity_props["mode"] = entity.mode
        entity_props["type"] = (
            mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
            if entity.directional
            else mujoco.mjtLightType.mjLIGHT_SPOT
        )
        entity_props["active"] = entity.active
        entity_props["castshadow"] = entity.cast_shadow
        entity_props["pos"] = entity.position
        entity_props["dir"] = entity.direction
        entity_props["ambient"] = entity.ambient
        entity_props["diffuse"] = entity.diffuse
        entity_props["specular"] = entity.specular
        entity_props["attenuation"] = entity.attenuation
        entity_props["cutoff"] = entity.cutoff
        entity_props["exponent"] = entity.exponent
        entity_props["bulbradius"] = entity.bulb_radius
        return entity_props


@dataclass(kw_only=True)
class MultiSimBuilder(ABC):
    """
    A builder to build a world in the Multiverse simulator.
    """

    _world: World | None = None
    """
    The world to be built.
    """

    element_names: SimulatorModelNames = field(
        init=False, default_factory=SimulatorModelNames
    )
    """
    The name every entity of the last world built is built under.
    """

    def build_world(self, *, world: World, file_path: str) -> None:
        """
        Builds the world in the simulator and saves it to a file.

        :param world: The world to be built.
        :param file_path: The file path to save the world to.
        """
        self._world = world
        self._asset_folder_path = os.path.join(os.path.dirname(file_path), "assets")

        root = Body(name=PrefixedName(name="world"))

        if not os.path.exists(self.asset_folder_path):
            os.makedirs(self.asset_folder_path)
        if len(self.world.bodies) == 0:
            with self.world.modify_world():
                self.world.add_body(body=root)
        elif self.world.root.name != root.name:
            # search for all Connection6DoF joints that are connected to the non "world" root
            # to change their parent to the new "world" root later.
            # Mujoco identifies all Connection6DoF joints as free joints.
            # Free joints in Mujoco need to be attached to the top level link
            # and the top level link needs the name "world"
            free_joint_bodies = [
                body
                for body in self.world.bodies
                if isinstance(body.parent_connection, Connection6DoF)
                and body.parent_connection.parent == self.world.root
            ]

            with world.modify_world():
                root_bodies = [
                    body for body in self.world.bodies if body.parent_connection is None
                ]
                self.world.add_body(body=root)
                for root_body in root_bodies:
                    connection = FixedConnection(parent=root, child=root_body)
                    self.world.add_connection(connection=connection)

            # attach free joint bodies to the new top level body in mujoco
            with world.modify_world():
                for free_joint_body in free_joint_bodies:
                    self.world.move_branch(branch_root=free_joint_body, new_parent=root)

        self.element_names = SimulatorModelNames()
        self._start_build(file_path=file_path)

        for body in world.bodies_topologically_sorted:
            self.build_body(body=body)

        for region in world.regions:
            self.build_region(region=region)

        for connection in world.connections_topologically_sorted:
            self._build_connection(connection=connection)

        for actuator in world.actuators:
            self._build_actuator(actuator=actuator)

        self._end_build(file_path=file_path)

    def build_body(self, *, body: Body) -> None:
        """
        Builds a body in the simulator including its shapes.

        :param body: The body to build.
        """
        self._build_body(body=body)
        for shape in {
            id(s): s for s in body.visual.shapes + body.collision.shapes
        }.values():
            self._build_shape(
                parent=body,
                shape=shape,
                is_visible=shape in body.visual,
                is_collidable=shape in body.collision,
            )
        for additional_property in body.simulator_additional_properties:
            if isinstance(additional_property, MultiSimCamera):
                self._build_camera(camera=additional_property)
            elif isinstance(additional_property, MultiSimLight):
                self._build_light(light=additional_property)

    def build_region(self, *, region: Region) -> None:
        """
        Builds a region in the simulator including its shapes.

        :param region: The region to build.
        """
        self._build_region(region=region)
        for shape in region.area:
            self._build_shape(
                parent=region, shape=shape, is_visible=True, is_collidable=False
            )

    @abstractmethod
    def _start_build(self, *, file_path: str) -> None:
        """
        Starts the building process for the simulator.

        :param file_path: The file path to save the world to.
        """
        raise NotImplementedError

    @abstractmethod
    def _end_build(self, *, file_path: str) -> None:
        """
        Ends the building process for the simulator and saves the world to a file.

        :param file_path: The file path to save the world to.
        """
        raise NotImplementedError

    @abstractmethod
    def _build_body(self, *, body: Body) -> None:
        """
        Builds a body in the simulator.

        :param body: The body to build.
        """
        raise NotImplementedError

    @abstractmethod
    def _build_region(self, *, region: Region) -> None:
        """
        Builds a region in the simulator.

        :param region: The region to build.
        """
        raise NotImplementedError

    @abstractmethod
    def _build_shape(
        self,
        *,
        parent: Body | Region,
        shape: Shape,
        is_visible: bool,
        is_collidable: bool,
    ):
        """
        Builds a shape in the simulator and attaches it to its parent body or region.

        :param parent: The parent body or region to attach the shape to.
        :param shape: The shape to build.
        :param is_visible: Whether the shape is visible.
        :param is_collidable: Whether the shape is collidable.
        """
        raise NotImplementedError

    @abstractmethod
    def _build_connection(self, *, connection: Connection) -> None:
        """
        Builds a connection in the simulator.

        :param connection: The connection to build.
        """
        raise NotImplementedError

    @abstractmethod
    def _build_actuator(self, *, actuator: Actuator) -> None:
        """
        Builds an actuator in the simulator.

        :param actuator: The actuator to build.
        """
        raise NotImplementedError

    @abstractmethod
    def _build_camera(self, *, camera: MultiSimCamera) -> None:
        """
        Builds a camera in the simulator.

        :param camera: The camera to build.
        """
        raise NotImplementedError

    @abstractmethod
    def _build_light(self, *, light: MultiSimLight) -> None:
        """
        Builds a light in the simulator.

        :param light: The light to build.
        """
        raise NotImplementedError

    @property
    def asset_folder_path(self) -> str:
        """
        The default file path to save the world to.
        """
        return self._asset_folder_path

    @property
    def world(self) -> World:
        return self._world


@dataclass(kw_only=True)
class WavefrontCopy:
    """
    An .obj copy of a mesh file MuJoCo cannot read.
    """

    mesh_file_path: str
    """
    The copy.
    """

    texture_file_path: str | None
    """
    The image the copy is textured with, written beside it, or ``None`` for an
    untextured mesh.
    """


@dataclass(kw_only=True)
class MujocoBuilder(MultiSimBuilder):
    """
    A builder to build a world in the Mujoco simulator.
    """

    spec: mujoco.MjSpec = field(default=mujoco.MjSpec())

    minimum_mass: float = 1e-3
    """
    The mass, in kilograms, every body weighs at least, so that a frame without an
    inertial or a shape can still move.
    """

    minimum_inertia: float = 1e-6
    """
    The moment of inertia, in kilogram square metres, every body has at least about each
    of its principal axes.
    """

    mesh_face_limit: int = 200_000
    """
    The most faces MuJoCo's STL decoder reads from one mesh file; a visual-only mesh
    with more is drawn from a decimated copy, see :meth:`_within_face_limit`.
    """

    planar_thickness_epsilon: float = 1e-4
    """
    Below this thickness (in meters, measured along a mesh's own best-fit-plane
    normal), a mesh is treated as near-planar for :meth:`_thicken_if_near_planar`.
    """

    _thickened_mesh_paths: dict[str, str] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    Memoizes :meth:`_thicken_if_near_planar` by input path, so a mesh referenced by
    many geoms (e.g. a screw reused across a whole object) is only loaded and checked
    once instead of once per reference.
    """

    _wavefront_copies: dict[str, WavefrontCopy] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    Memoizes :meth:`_wavefront_copy_of` by input path, so a mesh referenced by many
    geoms is copied, and its texture registered, once.
    """

    def _start_build(self, *, file_path: str) -> None:
        self.spec = mujoco.MjSpec()
        self.spec.modelname = "scene"
        self.spec.compiler.degree = 0
        # Some descriptions, such as the PR2's, give links an inertia no rigid body can
        # have, which MuJoCo refuses to compile unless it may correct them.
        self.spec.compiler.balanceinertia = True
        # A frame with neither an inertial nor a shape still needs some mass to move.
        self.spec.compiler.boundmass = self.minimum_mass
        self.spec.compiler.boundinertia = self.minimum_inertia
        self._thickened_mesh_paths = {}

    def _end_build(self, *, file_path: str) -> None:
        self._build_contact_exclusions()
        self._build_equalities()
        self._build_tendons()
        self.spec.compile()
        self.spec.to_file(file_path)
        import xml.etree.ElementTree as ET

        tree = ET.parse(file_path)
        root = tree.getroot()
        for compiler_element in root.iter("compiler"):
            # A body's own inertial wins; its geoms only stand in for one it lacks.
            compiler_element.set("inertiafromgeom", "auto")
            compiler_element.set("balanceinertia", "true")
            compiler_element.set("boundmass", str(self.minimum_mass))
            compiler_element.set("boundinertia", str(self.minimum_inertia))
        for body_id, body_element in enumerate(root.findall(".//body")):
            body_spec = self.spec.bodies[body_id + 1]
            if numpy.isclose(body_spec.mass, 0.0):
                continue
            inertial_element = body_element.find("inertial")
            if inertial_element is None:
                inertial_element = ET.SubElement(body_element, "inertial")
            inertial_element.attrib.clear()
            inertial_element.set("mass", f"{body_spec.mass}")
            inertial_element.set(
                "diaginertia", " ".join(map(str, body_spec.inertia.tolist()))
            )
            inertial_element.set("pos", " ".join(map(str, body_spec.ipos.tolist())))
            inertial_element.set("quat", " ".join(map(str, body_spec.iquat.tolist())))
        for material_id, material_element in enumerate(root.findall(".//material")):
            material_spec = self.spec.materials[material_id]
            texture_name = material_spec.textures[0]
            if texture_name != "":
                material_element.set("texture", texture_name)
        keyframe_element = ET.SubElement(root, "keyframe")
        key_element = ET.SubElement(keyframe_element, "key")
        key_element.set("name", "home")
        key_element.set("time", "0")
        qpos = []
        for body in self.world.bodies_topologically_sorted:
            if body.parent_connection is None:
                continue
            qpos += MujocoConnectionJoints.from_connection(
                connection=body.parent_connection,
                world=self.world,
                element_names=self.element_names,
            ).home_joint_positions()
        key_element.set("qpos", " ".join(map(str, qpos)))
        tree.write(file_path, encoding="utf-8", xml_declaration=True)

    def _build_body(self, *, body: Body) -> None:
        gravity_compensation = body.get_simulator_property_of_type(
            property_type=GravityCompensation
        )
        additional_properties = {}
        if gravity_compensation is not None:
            additional_properties["gravcomp"] = gravity_compensation.fraction
        self._build_mujoco_body(
            entity=body, additional_properties=additional_properties
        )

    def _build_region(self, *, region: Region) -> None:
        self._build_mujoco_body(entity=region)

    def _build_shape(
        self,
        *,
        parent: Body | Region,
        shape: Shape,
        is_visible: bool,
        is_collidable: bool,
    ):
        geom_props = MujocoGeomConverter.convert(
            entity=shape, visible=is_visible, collidable=is_collidable
        )
        parent_body_spec = self.body_spec_of(entity=parent)
        if geom_props["type"] == mujoco.mjtGeom.mjGEOM_MESH:
            if not self._parse_geom(geom_props=geom_props):
                logger.warning(
                    f"Mesh {shape.mesh} could not be parsed. Skipping geom {geom_props['name']}."
                )
                return
        else:
            texture_file_path = geom_props.pop("texture_file_path", None)
            texture_repeat = geom_props.pop("texture_repeat", (1.0, 1.0))
            texture_uniform = geom_props.pop("texture_uniform", False)
            if isinstance(texture_file_path, str):
                geom_props["material"] = self._register_texture_material(
                    texture_file_path=texture_file_path,
                    texture_repeat=texture_repeat,
                    texture_uniform=texture_uniform,
                )
        contact = shape.get_simulator_property_of_type(property_type=ContactParameters)
        if contact is not None:
            geom_props["friction"] = contact.friction.to_list()
            geom_props["condim"] = MujocoContactDimensionality.from_friction(
                friction=contact.friction
            )
            if contact.stiffness is not None:
                geom_props["solref"] = contact.stiffness.to_list()
            if contact.impedance is not None:
                geom_props["solimp"] = contact.impedance.to_list()
        mujoco_geom = shape.get_simulator_property_of_type(property_type=MujocoGeom)
        if mujoco_geom is not None:
            mujoco_geom_props = mujoco_geom.to_dict()
            if not is_collidable:
                # a visual-only geom keeps the contact masks the converter cleared
                mujoco_geom_props.pop("contype")
                mujoco_geom_props.pop("conaffinity")
            geom_props.update(mujoco_geom_props)
        geom_spec = parent_body_spec.add_geom(**geom_props)
        if geom_spec.type == mujoco.mjtGeom.mjGEOM_BOX and geom_spec.size[2] == 0:
            geom_spec.type = mujoco.mjtGeom.mjGEOM_PLANE
            geom_spec.size = [0, 0, 0.05]
        if geom_spec is None:
            raise MujocoEntityNotFoundError(
                entity_name=geom_props["name"],
                entity_type=mujoco.mjtObj.mjOBJ_GEOM,
                action="add",
            )

    def _create_stl_from_dae_mesh(
        self, *, original_mesh_file_path: str, stl_file_path: str
    ):
        """
        Creates an .stl mesh at the location specified by stl_file_path from the original .dae mesh.

        The copy is in metres, as the world reads the mesh: an STL file states no unit,
        so a Collada file declaring another unit, such as millimetres, is converted.

        :param original_mesh_file_path: filepath to the original .dae mesh
        :param stl_file_path: filepath to save the new .stl mesh to
        """
        logger.info(
            f"Converting Collada mesh to STL for MuJoCo: {original_mesh_file_path}"
        )
        trimesh_mesh = trimesh.load(original_mesh_file_path, force="mesh")
        if trimesh_mesh.units is not None:
            trimesh_mesh.convert_units("meters")

        trimesh_mesh.export(stl_file_path)

    def _wavefront_copy_of(self, *, mesh_file_path: str) -> WavefrontCopy:
        """
        Writes an .obj copy of a mesh file MuJoCo cannot read into the asset folder,
        with its material and texture image beside it.

        :param mesh_file_path: The mesh file to copy.
        :return: The copy.
        """
        if mesh_file_path in self._wavefront_copies:
            return self._wavefront_copies[mesh_file_path]
        copy_file_path = Path(
            self._asset_file_path_for(
                source_file_path=mesh_file_path, suffix=f".{MeshFileFormat.OBJ}"
            )
        )
        text, resources = trimesh.exchange.obj.export_obj(
            trimesh.load(mesh_file_path, force="mesh"),
            return_texture=True,
            mtl_name=copy_file_path.with_suffix(".mtl").name,
        )
        copy_file_path.write_text(text)
        for resource_name, content in resources.items():
            (copy_file_path.parent / resource_name).write_bytes(content)
        images = [
            str(copy_file_path.parent / resource_name)
            for resource_name in resources
            if not resource_name.endswith(".mtl")
        ]
        copy = WavefrontCopy(
            mesh_file_path=str(copy_file_path),
            texture_file_path=images[0] if images else None,
        )
        self._wavefront_copies[mesh_file_path] = copy
        return copy

    def _asset_file_path_for(self, *, source_file_path: str, suffix: str) -> str:
        """
        The path in the asset folder that a file derived from a source mesh is written
        to, distinct for every source file so that meshes sharing a file name never
        overwrite or reuse each other's derived files.

        :param source_file_path: The mesh the file is derived from.
        :param suffix: The text replacing the source file's extension, such as
            ``".stl"``.
        :return: The path, whose directory exists.
        """
        source_without_extension, _ = os.path.splitext(
            os.path.abspath(source_file_path)
        )
        asset_file_path = os.path.join(
            self.asset_folder_path, source_without_extension.lstrip(os.sep) + suffix
        )
        os.makedirs(os.path.dirname(asset_file_path), exist_ok=True)
        return asset_file_path

    def _mesh_name_for(
        self,
        *,
        mesh_file_path: str,
        mesh_scale: list[float],
        file_T_mesh: HomogeneousTransformationMatrix3Dimensional,
    ) -> str:
        """
        The name of the mesh asset for a mesh file at a scale and in a frame of its
        file, adding the asset to the spec if no geom used this file so yet.

        :param mesh_file_path: The mesh file MuJoCo loads.
        :param mesh_scale: The scale along x, y and z.
        :param file_T_mesh: The mesh's own frame in its file, see
            :attr:`~semantic_digital_twin.world_description.geometry.Mesh.file_T_mesh`.
        :return: The name, unique to this file, scale and frame.
        """
        file_T_mesh_matrix = file_T_mesh.to_np()
        reference_position = file_T_mesh_matrix[:3, 3]
        reference_orientation = numpy.zeros(4)
        mujoco.mju_mat2Quat(reference_orientation, file_T_mesh_matrix[:3, :3].flatten())
        for mesh in self.spec.meshes:
            if (
                mesh.file == mesh_file_path
                and numpy.allclose(mesh.scale, mesh_scale)
                and numpy.allclose(mesh.refpos, reference_position)
                and numpy.allclose(mesh.refquat, reference_orientation)
            ):
                return mesh.name
        mesh_name = os.path.splitext(os.path.basename(mesh_file_path))[0]
        if not numpy.allclose(mesh_scale, [1.0, 1.0, 1.0]):
            mesh_name += f"_{'_'.join(map(str, mesh_scale))}"
        if mesh_name in [mesh.name for mesh in self.spec.meshes]:
            mesh_name += f"_{len(self.spec.meshes)}"
        mesh = self.spec.add_mesh(name=mesh_name)
        mesh.file = mesh_file_path
        mesh.scale = mesh_scale
        mesh.refpos = reference_position
        mesh.refquat = reference_orientation
        return mesh_name

    def _thicken_if_near_planar(self, *, mesh_file_path: str) -> str:
        """
        MuJoCo cannot compute a convex hull for a mesh whose vertices are (near-)
        exactly coplanar - a flat, effectively two-dimensional panel with no enclosed
        volume - and raises "mesh ... has coplanar vertices, cannot compute convex
        hull" rather than compiling. Real CAD furniture sometimes ships geometry this
        way (a door or cover modelled as a single-sided sheet).

        MuJoCo hulls a mesh's vertex positions, not its exact topology, so the fix does
        not need to close the mesh into a topological solid: duplicating every vertex
        and offsetting the two copies apart by a small epsilon along the panel's own
        normal already gives MuJoCo a non-degenerate point cloud to hull, invisibly
        (the offset is a fraction of a millimeter for real furniture-scale meshes).

        The offset is scaled to the mesh's own extent (floored at
        ``planar_thickness_epsilon``): STL's float32 export loses precision at large
        enough coordinate magnitudes, so a mesh authored at a much larger scale than
        typical furniture (seen on one real ArtVIP object, tens of thousands of units
        across) needs a correspondingly larger absolute offset to remain distinguishable
        from zero once exported.

        :param mesh_file_path: The mesh file to check.
        :return: ``mesh_file_path`` unchanged if it already has meaningful thickness,
            otherwise the path to a thickened copy written into the asset folder.
        """
        if mesh_file_path in self._thickened_mesh_paths:
            return self._thickened_mesh_paths[mesh_file_path]

        trimesh_mesh = trimesh.load(mesh_file_path, force="mesh")
        centered_vertices = trimesh_mesh.vertices - trimesh_mesh.vertices.mean(axis=0)
        _, _, principal_axes = numpy.linalg.svd(centered_vertices, full_matrices=False)
        normal = principal_axes[-1]
        projections = centered_vertices @ normal
        thickness = projections.max() - projections.min()
        if thickness > self.planar_thickness_epsilon:
            self._thickened_mesh_paths[mesh_file_path] = mesh_file_path
            return mesh_file_path

        thickened_file_path = self._asset_file_path_for(
            source_file_path=mesh_file_path, suffix="_thickened.stl"
        )
        # Always (re)written rather than reused when already present on disk: two
        # different source meshes can share a basename (e.g. two objects each
        # containing a "cover.stl"), and an existence check keyed only on that name
        # would silently reuse a stale, geometrically wrong thickened mesh left over
        # from a previous build that wrote into the same asset folder.
        extent = numpy.linalg.norm(
            trimesh_mesh.vertices.max(axis=0) - trimesh_mesh.vertices.min(axis=0)
        )
        offset_magnitude = max(self.planar_thickness_epsilon, extent * 1e-5)
        offset = normal * (offset_magnitude / 2.0)
        vertex_count = len(trimesh_mesh.vertices)
        thickened = trimesh.Trimesh(
            vertices=numpy.concatenate(
                [trimesh_mesh.vertices + offset, trimesh_mesh.vertices - offset]
            ),
            faces=numpy.concatenate(
                [trimesh_mesh.faces, trimesh_mesh.faces[:, ::-1] + vertex_count]
            ),
            process=False,
        )
        thickened.export(thickened_file_path)
        self._thickened_mesh_paths[mesh_file_path] = thickened_file_path
        return thickened_file_path

    def _within_face_limit(self, *, mesh_file_path: str) -> str:
        """
        :param mesh_file_path: A mesh only drawn, never collided with.
        :return: The mesh, or, for an STL file with more faces than
            :attr:`mesh_face_limit`, a copy decimated to nine tenths of that limit,
            written to the asset folder.
        """
        if Path(mesh_file_path).suffix.lower() != f".{MeshFileFormat.STL}":
            return mesh_file_path
        trimesh_mesh = trimesh.load(mesh_file_path, force="mesh")
        if len(trimesh_mesh.faces) <= self.mesh_face_limit:
            return mesh_file_path
        decimated_file_path = self._asset_file_path_for(
            source_file_path=mesh_file_path, suffix=f"_decimated.{MeshFileFormat.STL}"
        )
        decimated = trimesh_mesh.simplify_quadric_decimation(
            face_count=self.mesh_face_limit * 9 // 10
        )
        decimated.export(decimated_file_path)
        logger.warning(
            f"Decimated the visual mesh {mesh_file_path} from "
            f"{len(trimesh_mesh.faces)} to {len(decimated.faces)} faces for MuJoCo, "
            f"which reads at most {self.mesh_face_limit} from an STL file."
        )
        return decimated_file_path

    def _parse_geom(self, *, geom_props: dict[str, Any]) -> bool:
        """
        Parses the geometry properties for a mesh geom. Adds the mesh to the spec if it doesn't exist.

        :param geom_props: The geometry properties to parse.
        :return: True if the mesh was parsed successfully, False otherwise.
        """
        mesh_entity = geom_props.pop("mesh")
        if isinstance(mesh_entity, Mesh):
            mesh_file_path = str(mesh_entity.local_file)
        else:
            raise NotImplementedError(
                f"Mesh type {type(mesh_entity)} not supported in Mujoco."
            )
        mesh_file_format = Path(mesh_file_path).suffix.removeprefix(".").lower()
        if mesh_file_format == MeshFileFormat.DAE:
            stl_file_path = self._asset_file_path_for(
                source_file_path=mesh_file_path, suffix=f".{MeshFileFormat.STL}"
            )
            # create a .stl mesh from the original .dae mesh, as a replacement. If it not already exists.
            if not os.path.exists(stl_file_path):
                self._create_stl_from_dae_mesh(
                    original_mesh_file_path=mesh_file_path, stl_file_path=stl_file_path
                )
            mesh_file_path = stl_file_path
        texture_file_path = geom_props.pop("texture_file_path", None)
        if mesh_file_format == MeshFileFormat.GLB:
            wavefront_copy = self._wavefront_copy_of(mesh_file_path=mesh_file_path)
            mesh_file_path = wavefront_copy.mesh_file_path
            texture_file_path = wavefront_copy.texture_file_path

        mesh_file_path = self._thicken_if_near_planar(mesh_file_path=mesh_file_path)
        if geom_props.get("contype") == 0:
            mesh_file_path = self._within_face_limit(mesh_file_path=mesh_file_path)

        mesh_scale = [mesh_entity.scale.x, mesh_entity.scale.y, mesh_entity.scale.z]
        geom_props["meshname"] = self._mesh_name_for(
            mesh_file_path=mesh_file_path,
            mesh_scale=mesh_scale,
            file_T_mesh=mesh_entity.file_T_mesh,
        )
        if isinstance(texture_file_path, str):
            geom_props["material"] = self._register_texture_material(
                texture_file_path=texture_file_path
            )
        return True

    def _register_texture_material(
        self,
        *,
        texture_file_path: str,
        texture_repeat: tuple[float, float] = (1.0, 1.0),
        texture_uniform: bool = False,
    ) -> str:
        """
        Registers a texture and a material referencing it in the spec, unless a texture or
        material of the same derived name is already registered.

        RoboCasa's asset pipeline reuses generic texture basenames (e.g. "T_BC001.png")
        across many unrelated fixtures' own distinct texture files, so the basename alone is
        not a valid dedup/uniqueness key: two different fixtures' textures with the same
        basename would otherwise collide onto whichever one was registered first. Suffixing
        with a hash of the full path keeps the same file deduplicated (reused) while keeping
        different files (even same basename) distinct.

        :param texture_file_path: The texture image's file path.
        :param texture_repeat: How many times the texture tiles across the surface.
        :param texture_uniform: Whether the texture is scaled uniformly across the surface.
        :return: The name of the material referencing the texture, to set on a geom's
            "material" property. Returned even if the texture file does not exist on disk (the
            geom is still given a material name, just one with no actual texture registered).
        """
        path_hash = hashlib.md5(
            os.path.abspath(texture_file_path).encode()
        ).hexdigest()[:8]
        texture_name = (
            f"{os.path.splitext(os.path.basename(texture_file_path))[0]}_{path_hash}"
        )
        material_name = texture_name
        if material_name.startswith("T_"):
            material_name = material_name[2:]
        material_name = f"M_{material_name}"

        texture_already_registered = texture_name in [
            self.spec.textures[i].name for i in range(len(self.spec.textures))
        ]
        material_already_registered = material_name in [
            self.spec.materials[i].name for i in range(len(self.spec.materials))
        ]
        if (
            not texture_already_registered
            and not material_already_registered
            and os.path.exists(texture_file_path)
        ):
            self.spec.add_texture(
                name=texture_name,
                type=mujoco.mjtTexture.mjTEXTURE_2D,
                file=texture_file_path,
            )
            material = self.spec.add_material(name=material_name)
            material.textures[0] = texture_name
            material.texrepeat = list(texture_repeat)
            material.texuniform = texture_uniform
        return material_name

    def _build_connection(self, *, connection: Connection) -> None:
        MujocoConnectionJoints.from_connection(
            connection=connection, world=self.world, element_names=self.element_names
        ).build(builder=self)

    def _build_actuator(self, *, actuator: Actuator) -> None:
        [degree_of_freedom] = actuator.dofs
        self._add_actuator(
            actuator=actuator,
            name=self.element_names.element_name(entity=actuator),
            transmission=self._transmission_for_degree_of_freedom(
                degree_of_freedom=degree_of_freedom
            ),
        )

    def build_actuator_on_joint(
        self, *, actuator: Actuator, name: str, joint_name: str
    ) -> None:
        """
        Add a MuJoCo actuator working like one of the world's actuators on another
        joint.

        :param actuator: The actuator of the world whose kind and gains it takes.
        :param name: The name of the MuJoCo actuator.
        :param joint_name: The joint it drives.
        """
        self._add_actuator(
            actuator=actuator,
            name=name,
            transmission={
                MujocoActuatorProperty.TARGET: joint_name,
                MujocoActuatorProperty.TRANSMISSION_TYPE: mujoco.mjtTrn.mjTRN_JOINT,
            },
        )

    def _add_actuator(
        self, *, actuator: Actuator, name: str, transmission: dict[str, Any]
    ) -> None:
        """
        :param actuator: The actuator of the world whose kind and gains the MuJoCo
            actuator takes.
        :param name: The name of the MuJoCo actuator.
        :param transmission: What the MuJoCo actuator drives.
        """
        actuator_props = MujocoActuatorConverter.convert(entity=actuator)
        actuator_props.pop("dof_names")
        actuator_props["name"] = name
        actuator_props.update(transmission)
        actuator_spec = self.spec.add_actuator(**actuator_props)
        if actuator_spec is None:
            raise MujocoEntityNotFoundError(
                entity_name=name,
                entity_type=mujoco.mjtObj.mjOBJ_ACTUATOR,
                action="add",
            )

    def _transmission_for_degree_of_freedom(
        self, *, degree_of_freedom: DegreeOfFreedom
    ) -> dict[str, Any]:
        """
        :param degree_of_freedom: The degree of freedom an actuator drives.
        :return: The actuator's transmission properties: the joint moving that degree
            of freedom, or the tendon of its name if no joint does.
        """
        connection = next(
            (
                candidate
                for candidate in self.world.connections
                if any(dof.id == degree_of_freedom.id for dof in candidate.dofs)
            ),
            None,
        )
        if connection is None:
            return {
                MujocoActuatorProperty.TARGET: degree_of_freedom.name.name,
                MujocoActuatorProperty.TRANSMISSION_TYPE: mujoco.mjtTrn.mjTRN_TENDON,
            }
        joint_name = MujocoConnectionJoints.from_connection(
            connection=connection, world=self.world, element_names=self.element_names
        ).joint_name_of(degree_of_freedom=degree_of_freedom)
        joint_spec = self._find_entity(
            entity_type=mujoco.mjtObj.mjOBJ_JOINT, entity_name=joint_name
        )
        if joint_spec is None:
            raise MujocoEntityNotFoundError(
                entity_name=joint_name,
                entity_type=mujoco.mjtObj.mjOBJ_JOINT,
            )
        return {
            MujocoActuatorProperty.TARGET: joint_spec.name,
            MujocoActuatorProperty.TRANSMISSION_TYPE: mujoco.mjtTrn.mjTRN_JOINT,
        }

    def _build_camera(self, *, camera: MultiSimCamera) -> None:
        camera_name = camera.name
        camera_props = MujocoCameraConverter.convert(entity=camera)
        camera_props.pop("body")
        camera_spec = self.body_spec_of(entity=camera.body).add_camera(**camera_props)
        if camera_spec is None:
            raise MujocoEntityNotFoundError(
                entity_name=camera_name,
                entity_type=mujoco.mjtObj.mjOBJ_CAMERA,
                action="add",
            )

    def _build_light(self, *, light: MultiSimLight) -> None:
        """
        Builds a light in the Mujoco spec, attached to its parent body.

        :param light: The light to build.
        """
        light_name = light.name
        light_props = MujocoLightConverter.convert(entity=light)
        light_props.pop("body")
        light_spec = self.body_spec_of(entity=light.body).add_light(**light_props)
        if light_spec is None:
            raise MujocoEntityNotFoundError(
                entity_name=light_name,
                entity_type=mujoco.mjtObj.mjOBJ_LIGHT,
                action="add",
            )

    def _build_mujoco_body(
        self,
        *,
        entity: KinematicStructureEntity,
        additional_properties: dict[str, Any] | None = None,
    ):
        """
        Builds a kinematic structure entity as a body in the Mujoco spec: MuJoCo has no
        regions, so a region is a body like any other.

        :param entity: The entity to build.
        :param additional_properties: Properties only one kind of entity carries, such
            as a body's gravity compensation, merged in by the caller that knows its
            kind.
        """
        body_name = self.element_names.element_name(entity=entity)
        if entity is self.world.root:
            return
        body_props = MujocoKinematicStructureEntityConverter.convert(entity=entity)
        body_props["name"] = body_name
        body_props.update(additional_properties or {})
        mujoco_body = entity.get_simulator_property_of_type(property_type=MujocoBody)
        if mujoco_body is not None:
            body_props["mocap"] = mujoco_body.motion_capture
        body_spec = self.body_spec_of(entity=entity.parent_connection.parent).add_body(
            **body_props
        )
        if body_spec is None:
            raise MujocoEntityNotFoundError(
                entity_name=body_name,
                entity_type=mujoco.mjtObj.mjOBJ_BODY,
                action="add",
            )

    def _build_contact_exclusions(self):
        """
        Tell MuJoCo which pairs of a robot's own bodies never to check for contact: the
        pairs the world's own collision rules allow to collide.

        A description's neighbouring links overlap where they meet, so two links left
        to collide hold the joint between them still with the very contact the rules
        exist to ignore, and no servo can drive it. Only pairs within one robot are
        excluded: a rule excusing two other bodies says the planner need not check
        them, not that they pass through each other.
        """
        body_to_robot = self.world.robot_body_to_robot_mapping
        excluded: set[tuple[str, str]] = set()
        for rule in self.world.collision_manager.ignore_collision_rules:
            rule.update(world=self.world)
            for collision_check in rule.allowed_collision_pairs:
                self._exclude_robot_contact(
                    body_a=collision_check.body_a,
                    body_b=collision_check.body_b,
                    body_to_robot=body_to_robot,
                    excluded=excluded,
                )
            for body in rule.allowed_collision_bodies:
                for other in self.world.bodies_with_collision:
                    self._exclude_robot_contact(
                        body_a=body,
                        body_b=other,
                        body_to_robot=body_to_robot,
                        excluded=excluded,
                    )

    def _exclude_robot_contact(
        self,
        *,
        body_a: Body,
        body_b: Body,
        body_to_robot: dict[Body, Any],
        excluded: set[tuple[str, str]],
    ) -> None:
        """
        Exclude one pair from contact checking if both bodies belong to the same robot
        and the pair was not excluded yet.

        :param body_a: One of the two bodies.
        :param body_b: The other.
        :param body_to_robot: Which robot each body belongs to, if any.
        :param excluded: The pairs excluded so far, extended in place.
        """
        if body_a is body_b:
            return
        robot = body_to_robot.get(body_a)
        if robot is None or body_to_robot.get(body_b) is not robot:
            return
        pair = tuple(
            sorted(
                (
                    self.body_spec_of(entity=body_a).name,
                    self.body_spec_of(entity=body_b).name,
                )
            )
        )
        if pair in excluded:
            return
        excluded.add(pair)
        self.exclude_contact(body_a=body_a, body_b=body_b)

    def exclude_contact(self, *, body_a: Body, body_b: Body) -> None:
        """
        Tell MuJoCo never to check the two bodies for contact with each other.

        :param body_a: One of the two bodies.
        :param body_b: The other.
        """
        pair = sorted(
            (
                self.body_spec_of(entity=body_a).name,
                self.body_spec_of(entity=body_b).name,
            )
        )
        self.spec.add_exclude(name="_".join(pair), bodyname1=pair[0], bodyname2=pair[1])

    def _build_equalities(self):
        """
        Builds all equalities in the Mujoco spec.
        """
        for mujoco_equality in self.world.simulator_additional_properties:
            if isinstance(mujoco_equality, MujocoEquality):
                equality = self.spec.add_equality()
                equality.type = mujoco_equality.type
                equality.objtype = mujoco_equality.object_type
                equality.name1 = mujoco_equality.name_1
                equality.name2 = mujoco_equality.name_2
                equality.data = mujoco_equality.data

    def _build_tendons(self):
        """
        Builds all tendons in the Mujoco spec.
        """
        for mujoco_tendon in self.world.simulator_additional_properties:
            if isinstance(mujoco_tendon, MujocoTendon):
                tendon: mujoco.MjsTendon = self.spec.add_tendon()
                tendon.name = mujoco_tendon.name
                tendon.actfrclimited = mujoco_tendon.actuator_force_limited
                tendon.actfrcrange = mujoco_tendon.actuator_force_range
                tendon.armature = mujoco_tendon.armature
                tendon.damping = (
                    mujoco_tendon.damping[0]
                    if mujoco.mj_version() < 3007000
                    else mujoco_tendon.damping
                )
                tendon.frictionloss = mujoco_tendon.frictionloss
                tendon.group = mujoco_tendon.group
                tendon.limited = mujoco_tendon.limited
                tendon.margin = mujoco_tendon.margin
                tendon.material = mujoco_tendon.material
                tendon.range = mujoco_tendon.range
                tendon.rgba = mujoco_tendon.rgba.to_red_green_blue_opacity()
                tendon.solimp_friction = mujoco_tendon.solver_impedance_friction
                tendon.solimp_limit = mujoco_tendon.solver_impedance_limit
                tendon.solref_friction = mujoco_tendon.solver_reference_friction
                tendon.solref_limit = mujoco_tendon.solver_reference_limit
                tendon.springlength = mujoco_tendon.spring_length
                tendon.stiffness = (
                    mujoco_tendon.stiffness[0]
                    if mujoco.mj_version() < 3007000
                    else mujoco_tendon.stiffness
                )
                tendon.width = mujoco_tendon.width
                for joint_name, joint_coef in mujoco_tendon.joints.items():
                    tendon.wrap_joint(joint_name, joint_coef)

    def body_spec_of(self, *, entity: KinematicStructureEntity) -> mujoco.MjsBody:
        """
        :param entity: An entity already built into the model.
        :return: The body the entity is built as.
        """
        body_name = self.element_names.element_name(entity=entity)
        body_spec = self._find_entity(
            entity_type=mujoco.mjtObj.mjOBJ_BODY, entity_name=body_name
        )
        if body_spec is None:
            raise MujocoEntityNotFoundError(
                entity_name=body_name, entity_type=mujoco.mjtObj.mjOBJ_BODY
            )
        return body_spec

    def _find_entity(
        self,
        *,
        entity_type: mujoco.mjtObj,
        entity_name: str,
    ) -> mujoco.MjsBody | mujoco.MjsGeom | mujoco.MjsJoint | mujoco.MjsSite | None:
        """
        Finds an entity in the Mujoco spec by its type and name.

        :param entity_type: The type of the entity.
        :param entity_name: The name of the entity.
        :return: The entity if found, None otherwise.
        """
        entity_type_str = entity_type.name.replace("mjOBJ_", "").lower()
        if mujoco.mj_version() >= 330:
            return self.spec.__getattribute__(entity_type_str)(entity_name)
        else:
            return self.spec.__getattribute__(f"find_{entity_type_str}")(entity_name)


@dataclass(kw_only=True)
class EntitySpawner(ABC):
    """
    A spawner to spawn a WorldEntity object in the Multiverse simulator.
    """

    entity_type: ClassVar[type[Any]] = Any
    """
    The type of the entity to spawn.
    """

    element_names: SimulatorModelNames = field(kw_only=True)
    """
    The name every entity is spawned under, shared with the model it is spawned into.
    """

    @classmethod
    def spawn(
        cls,
        *,
        simulator: BaseSimulator,
        entity: entity_type,  # type: ignore
        element_names: SimulatorModelNames,
    ) -> bool:
        """
        Spawns a WorldEntity object in the Multiverse simulator.

        :param simulator: The Multiverse simulator to spawn the entity in.
        :param entity: The WorldEntity object to spawn.
        :param element_names: The name every entity is spawned under, shared with the
            model it is spawned into.

        :return: True if the entity was spawned successfully, False otherwise.
        """
        for subclass in recursive_subclasses(cls):
            if (
                not inspect.isabstract(subclass)
                and not inspect.isabstract(subclass.entity_type)
                and type(entity) is subclass.entity_type
            ):
                return subclass(element_names=element_names)._spawn(
                    simulator=simulator, entity=entity
                )
        raise NotImplementedError(f"No converter found for entity type {type(entity)}.")

    @abstractmethod
    def _spawn(self, *, simulator: BaseSimulator, entity: Any) -> bool:
        """
        The actual spawning method to be implemented by subclasses.

        :param simulator: The Multiverse simulator to spawn the entity in.
        :param entity: The WorldEntity object to spawn.
        :return: True if the entity was spawned successfully, False otherwise.
        """
        raise NotImplementedError


@dataclass(kw_only=True)
class KinematicStructureEntitySpawner(EntitySpawner):
    """
    A spawner to spawn a KinematicStructureEntity object in the Multiverse simulator.
    """

    entity_type: ClassVar[type[KinematicStructureEntity]] = KinematicStructureEntity
    """
    The type of the entity to spawn.
    """

    def _spawn(
        self, *, simulator: BaseSimulator, entity: KinematicStructureEntity
    ) -> bool:
        """
        Spawns a KinematicStructureEntity object in the Multiverse simulator including its shapes.

        :param simulator: The Multiverse simulator to spawn the entity in.
        :param entity: The KinematicStructureEntity object to spawn.

        :return: True if the entity and its shapes were spawned successfully, False otherwise.
        """
        return self._spawn_kinematic_structure_entity(
            simulator=simulator, entity=entity
        ) and self._spawn_shapes(simulator, entity)

    @abstractmethod
    def _spawn_kinematic_structure_entity(
        self, *, simulator: BaseSimulator, entity: KinematicStructureEntity
    ) -> bool:
        """
        Spawns a KinematicStructureEntity object in the Multiverse simulator.

        :param simulator: The Multiverse simulator to spawn the entity in.
        :param entity: The KinematicStructureEntity object to spawn.

        :return: True if the entity was spawned successfully, False otherwise.
        """
        raise NotImplementedError

    @called_positionally
    @abstractmethod
    def _spawn_shapes(
        self, simulator: BaseSimulator, entity: KinematicStructureEntity
    ) -> bool:
        """
        Spawns the shapes of a KinematicStructureEntity object in the Multiverse simulator.

        :param simulator: The Multiverse simulator to spawn the shapes in.
        :param entity: The KinematicStructureEntity object whose shapes to spawn.

        :return: True if all shapes were spawned successfully, False otherwise.
        """
        raise NotImplementedError

    @abstractmethod
    def _spawn_shape(
        self,
        *,
        parent: Body | Region,
        simulator: BaseSimulator,
        shape: Shape,
        visible: bool,
        collidable: bool,
    ) -> bool:
        """
        Spawns a shape in the Multiverse simulator and attaches it to its parent body or region.

        :param parent: The parent body or region to attach the shape to.
        :param simulator: The Multiverse simulator to spawn the shape in.
        :param shape: The shape to spawn.
        :param visible: Whether the shape is visible.
        :param collidable: Whether the shape is collidable.

        :return: True if the shape was spawned successfully, False otherwise.
        """
        raise NotImplementedError


@dataclass(kw_only=True)
class BodySpawner(KinematicStructureEntitySpawner, ABC):
    """
    A spawner to spawn a Body object in the Multiverse simulator.
    """

    entity_type: ClassVar[type[Body]] = Body
    """
    The type of the entity to spawn.
    """

    @called_positionally
    def _spawn_shapes(self, simulator: BaseSimulator, parent: Body) -> bool:
        return all(
            self._spawn_shape(
                parent=parent,
                simulator=simulator,
                shape=shape,
                visible=shape in parent.visual or not parent.visual,
                collidable=shape in parent.collision,
            )
            for shape in {
                id(s): s for s in parent.visual.shapes + parent.collision.shapes
            }.values()
        )


@dataclass(kw_only=True)
class RegionSpawner(KinematicStructureEntitySpawner, ABC):
    """
    A spawner to spawn a Region object in the Multiverse simulator.
    """

    entity_type: ClassVar[type[Region]] = Region
    """
    The type of the entity to spawn.
    """

    @called_positionally
    def _spawn_shapes(self, simulator: BaseSimulator, parent: Region) -> bool:
        return all(
            self._spawn_shape(
                parent=parent,
                simulator=simulator,
                shape=shape,
                visible=True,
                collidable=False,
            )
            for shape in parent.area
        )


@dataclass(kw_only=True)
class ConnectionSpawner(EntitySpawner):
    """
    A spawner to spawn a Connection object in the simulator.
    """

    entity_type: ClassVar[type[Connection]] = Connection
    """
    The type of the entity to spawn.
    """

    def _spawn(self, *, simulator: BaseSimulator, entity: Connection) -> bool:
        """
        Spawns a Connection object in the simulator, including its dof and its child body.

        :param simulator: The simulator to spawn the Connection in.
        :param entity: The Connection object to spawn.

        :return: True if the Connection was spawned successfully, False otherwise.
        """
        return self._spawn_connection(simulator=simulator, connection=entity)

    @abstractmethod
    def _spawn_connection(
        self, *, simulator: BaseSimulator, connection: Connection
    ) -> bool:
        """
        Spawns a Connection object in the simulator.

        :param simulator: The simulator to spawn the Connection in.
        :param connection: The Connection object to spawn.

        :return: True if the Connection was spawned successfully, False otherwise.
        """
        raise NotImplementedError


@dataclass(kw_only=True)
class FixedConnectionSpawner(ConnectionSpawner, ABC):
    """
    A spawner to spawn a FixedConnection object in the simulator.
    """

    entity_type: ClassVar[type[Connection]] = FixedConnection
    """
    The type of the entity to spawn.
    """


@dataclass(kw_only=True)
class Connection1DOFSpawner(ConnectionSpawner, ABC):
    """
    A spawner to spawn an ActiveConnection1DOF object in the simulator.
    """

    entity_type: ClassVar[type[Connection]] = ActiveConnection1DOF
    """
    The type of the entity to spawn.
    """


@dataclass(kw_only=True)
class ConnectionScrewAxisSpawner(ConnectionSpawner, ABC):
    """
    A spawner to spawn a ScrewAxisConnection object in the simulator.
    """

    entity_type: ClassVar[type[Connection]] = ScrewAxisConnection
    """
    The type of the entity to spawn.
    """


@dataclass(kw_only=True)
class Connection6DOFSpawner(ConnectionSpawner, ABC):
    """
    A spawner to spawn a Connection6DoF object in the simulator.
    """

    entity_type: ClassVar[type[Connection]] = Connection6DoF
    """
    The type of the entity to spawn.
    """


@dataclass(kw_only=True)
class ActuatorSpawner(EntitySpawner):
    """
    A spawner to spawn an Actuator object in the simulator.
    """

    entity_type: ClassVar[type[Actuator]] = Actuator
    """
    The type of the entity to spawn.
    """

    def _spawn(self, *, simulator: BaseSimulator, entity: Actuator) -> bool:
        """
        Spawns an Actuator object in the simulator, including its dof.

        :param simulator: The simulator to spawn the entity in.
        :param entity: The Actuator object to spawn.

        :return: True if the entity is spawned successfully, False otherwise.
        """
        return self._spawn_actuator(simulator=simulator, actuator=entity)

    @abstractmethod
    def _spawn_actuator(self, *, simulator: BaseSimulator, actuator: Actuator) -> bool:
        """
        Spawns an Actuator object in the simulator.

        :param simulator: The simulator to spawn the entity in.
        :param actuator: The Actuator object to spawn.

        :return: True if the Actuator was spawned successfully, False otherwise.
        """
        raise NotImplementedError


@dataclass(kw_only=True)
class MujocoEntitySpawner(EntitySpawner, ABC):
    """
    A spawner to spawn a WorldEntity object in the Mujoco simulator.
    """

    def _add_to_simulator(
        self,
        *,
        simulator: MujocoSimulator,
        entity: KinematicStructureEntity | Connection | Actuator,
        element_type: MujocoElementType,
        properties: dict[str, Any],
        parent: KinematicStructureEntity | None = None,
    ) -> bool:
        """
        Add an entity to the simulator's model under the name the model knows it by.

        :param simulator: The simulator to add the entity to.
        :param entity: The entity to add.
        :param element_type: The kind of element the entity is added as.
        :param properties: The properties of the element, apart from its name.
        :param parent: The entity whose body the element is added to, if it is added
            to one.
        :return: Whether the simulator added the element.
        """
        result = simulator.add_entity(
            entity_name=self.element_names.element_name(entity=entity),
            entity_type=element_type,
            entity_properties=properties,
            parent_name=None
            if parent is None
            else self.element_names.element_name(entity=parent),
        )
        return (
            result.type
            == SimulatorCallbackResult.ResultType.SUCCESS_AFTER_EXECUTION_ON_MODEL
        )


@dataclass(kw_only=True)
class MujocoKinematicStructureEntitySpawner(
    MujocoEntitySpawner, KinematicStructureEntitySpawner, ABC
):
    """
    A spawner to spawn a KinematicStructureEntity object in the Mujoco simulator.
    """

    def _spawn_kinematic_structure_entity(
        self, *, simulator: MujocoSimulator, entity: KinematicStructureEntity
    ) -> bool:
        kinematic_structure_entity_props = (
            MujocoKinematicStructureEntityConverter.convert(entity=entity)
        )
        del kinematic_structure_entity_props["name"]
        return self._add_to_simulator(
            simulator=simulator,
            entity=entity,
            element_type=MujocoElementType.BODY,
            properties=kinematic_structure_entity_props,
            parent=entity.parent_connection.parent,
        )

    def _spawn_shape(
        self,
        *,
        parent: Body,
        simulator: MujocoSimulator,
        shape: Shape,
        visible: bool,
        collidable: bool,
    ) -> bool:
        shape_props = MujocoGeomConverter.convert(
            entity=shape, visible=visible, collidable=collidable
        )
        shape_name = shape_props.pop("name")
        result = simulator.add_entity(
            entity_name=shape_name,
            entity_type=MujocoElementType.GEOM,
            entity_properties=shape_props,
            parent_name=self.element_names.element_name(entity=parent),
        )
        return (
            result.type
            == SimulatorCallbackResult.ResultType.SUCCESS_AFTER_EXECUTION_ON_MODEL
        )


@dataclass(kw_only=True)
class MujocoBodySpawner(MujocoKinematicStructureEntitySpawner, BodySpawner):
    """
    A spawner to spawn a Body object in the Mujoco simulator.
    """

    ...


@dataclass(kw_only=True)
class MujocoRegionSpawner(MujocoKinematicStructureEntitySpawner, RegionSpawner):
    """
    A spawner to spawn a Region object in the Mujoco simulator.
    """

    ...


@dataclass(kw_only=True)
class MujocoConnectionSpawner(MujocoEntitySpawner, ConnectionSpawner):
    """
    A spawner to spawn a Connection object in the Mujoco simulator.
    """

    mujoco_joint_converter: ClassVar[type[MujocoJointConverter]] = Any

    def _spawn_connection(
        self, *, simulator: MujocoSimulator, connection: Connection
    ) -> bool:
        joint_props = Mujoco1DOFJointConverter.convert(entity=connection)
        del joint_props["name"]
        return self._add_to_simulator(
            simulator=simulator,
            entity=connection,
            element_type=MujocoElementType.JOINT,
            properties=joint_props,
            parent=connection.child,
        )


@dataclass(kw_only=True)
class MujocoFixedConnectionSpawner(MujocoEntitySpawner, FixedConnectionSpawner):
    """
    This spawner does nothing. FixedConnections are implicitly created in Mujoco.
    """

    def _spawn_connection(
        self, *, simulator: MujocoSimulator, connection: Connection
    ) -> bool:
        return True


@dataclass(kw_only=True)
class MujocoScrewAxisJointSpawner(MujocoConnectionSpawner, ConnectionScrewAxisSpawner):
    """
    A spawner to spawn a ScrewAxisConnection object in the MuJoCo simulator.
    """

    mujoco_joint_converter: ClassVar[type[MujocoJointConverter]] = (
        MujocoScrewAxisJointConverter
    )
    """
    The converter that turns the connection into a MuJoCo joint.
    """


@dataclass(kw_only=True)
class MujocoFreejointSpawner(MujocoEntitySpawner, Connection6DOFSpawner):
    """
    A spawner to spawn a Connection6DoF object in the MuJoCo simulator.
    """

    def _spawn_connection(
        self, *, simulator: MujocoSimulator, connection: Connection
    ) -> bool:
        return self._add_to_simulator(
            simulator=simulator,
            entity=connection,
            element_type=MujocoElementType.JOINT,
            properties={"type": mujoco.mjtJoint.mjJNT_FREE},
            parent=connection.child,
        )


@dataclass(kw_only=True)
class MujocoActuatorSpawner(MujocoEntitySpawner, ActuatorSpawner):
    """
    A spawner to spawn a MujocoActuator object in the MuJoCo simulator.
    """

    def _spawn_actuator(
        self, *, simulator: MujocoSimulator, actuator: Actuator
    ) -> bool:
        actuator_props = MujocoActuatorConverter.convert(entity=actuator)
        del actuator_props["name"]
        del actuator_props["dof_names"]
        [degree_of_freedom] = actuator.dofs
        connection = next(
            (
                candidate
                for candidate in actuator._world.connections
                if degree_of_freedom in candidate.dofs
            ),
            None,
        )
        if connection is None:
            raise MujocoEntityNotFoundError(
                entity_name=degree_of_freedom.name.name,
                entity_type=mujoco.mjtObj.mjOBJ_JOINT,
            )
        joint_name = MujocoConnectionJoints.from_connection(
            connection=connection,
            world=actuator._world,
            element_names=self.element_names,
        ).joint_name_of(degree_of_freedom=degree_of_freedom)
        joint_spec = simulator.get_joint(joint_name=joint_name).result
        if joint_spec is None:
            raise MujocoEntityNotFoundError(
                entity_name=joint_name,
                entity_type=mujoco.mjtObj.mjOBJ_JOINT,
            )
        actuator_props[MujocoActuatorProperty.TARGET] = joint_spec.name
        actuator_props[MujocoActuatorProperty.TRANSMISSION_TYPE] = (
            mujoco.mjtTrn.mjTRN_JOINT
        )
        return self._add_to_simulator(
            simulator=simulator,
            entity=actuator,
            element_type=MujocoElementType.ACTUATOR,
            properties=actuator_props,
        )


@dataclass(eq=False, kw_only=True)
class _MultiSimStateCallback(StateChangeCallback):
    """
    Sibling callback owned by a :class:`MultiSimSynchronizer`. Forwards
    world-state-change notifications to the synchronizer so it can push the
    new world state into its simulator.
    """

    synchronizer: MultiSimSynchronizer = field(kw_only=True)

    def on_state_change(self, **kwargs):
        self.synchronizer._on_state_change()


@dataclass(eq=False, kw_only=True)
class MultiSimSynchronizer(ModelChangeCallback, ABC):
    """
    A callback to synchronize the world model with the simulator.

    Listens to world *model* changes (entity/connection/actuator additions)
    via the :class:`ModelChangeCallback` base and spawns the matching entities
    in the simulator. In addition, a sibling :class:`_MultiSimStateCallback`
    is created in ``__post_init__`` that listens to world *state* changes and
    routes them to :meth:`_on_state_change` so concrete synchronizers can
    push the new state into the simulator (the *world → sim* direction).
    """

    simulator: BaseSimulator = field(kw_only=True)
    """
    The simulator to synchronize with the world.
    """

    entity_converter: type[EntityConverter] = NoneType
    """
    The converter to convert WorldEntity, Shape, and Connection objects to dictionaries of properties for the simulator.
    """

    entity_spawner: type[EntitySpawner] = NoneType
    """
    The spawner to spawn WorldEntity, Shape, and Connection objects in the simulator.
    """

    element_names: SimulatorModelNames = field(kw_only=True)
    """
    The name every entity of the world is built into the simulator's model under.
    """

    _state_callback: _MultiSimStateCallback | None = field(
        init=False, default=None, repr=False
    )
    """
    Sibling state-change callback registered in ``world.state.state_change_callbacks``.
    """

    def __post_init__(self):
        super().__post_init__()
        self._state_callback = _MultiSimStateCallback(
            _world=self._world,
            synchronizer=self,
        )

    def on_model_change(self, **kwargs):
        for modification in self._world._model_manager.model_modification_blocks[-1]:
            if isinstance(modification, AddKinematicStructureEntityModification):
                entity = modification.kinematic_structure_entity
                self.entity_spawner.spawn(
                    simulator=self.simulator,
                    entity=entity,
                    element_names=self.element_names,
                )
            elif isinstance(modification, AddConnectionModification):
                self.entity_spawner.spawn(
                    simulator=self.simulator,
                    entity=modification.connection,
                    element_names=self.element_names,
                )
            elif isinstance(modification, MoveBranchModification):
                self.entity_spawner.spawn(
                    simulator=self.simulator,
                    entity=self._world.get_parent_connection_by_child_id(
                        child_id=modification.child_id
                    ),
                    element_names=self.element_names,
                )
            elif isinstance(modification, AddActuatorModification):
                entity = modification.actuator
                self.entity_spawner.spawn(
                    simulator=self.simulator,
                    entity=entity,
                    element_names=self.element_names,
                )

    def stop(self):
        if self._state_callback is not None:
            self._state_callback.stop()
            self._state_callback = None
        super().stop()

    @abstractmethod
    def _on_state_change(self) -> None:
        """
        Push the current ``world.state`` into the backing simulator.

        Called from the thread that mutated ``world.state`` (typically the
        user thread). Concrete subclasses implement the simulator-specific
        write path.
        """
        raise NotImplementedError


@dataclass(kw_only=True)
class JointBackedConnection:
    """
    A connection paired with the MuJoCo joint that backs it.

    Resolving a connection to its joint costs a name lookup, so the two sync
    directions carry the resolved address alongside the connection rather than
    each looking it up again.
    """

    connection: Connection
    """
    The connection in the world.
    """

    qpos_address: int
    """
    Index at which this joint's values start in ``_mj_data.qpos``.
    """


@dataclass(kw_only=True)
class MujocoServoCommands:
    """
    What a :class:`MujocoSynchronizer` has commanded its actuators to at one moment.
    """

    position_set_points: dict[UUID, float]
    """
    The position each position servo is commanded to, by the id of its degree of freedom.
    """

    sent_controls: dict[str, float]
    """
    The control input last handed to each actuator, by the actuator's name.
    """


@dataclass(eq=False, kw_only=True)
class MujocoSynchronizer(MultiSimSynchronizer):
    """
    Synchronizes a world with a running MuJoCo simulation.
    """

    simulator: MujocoSimulator
    entity_converter: type[EntityConverter] = field(default=MujocoConverter)
    entity_spawner: type[EntitySpawner] = field(default=MujocoEntitySpawner)

    UNTHROTTLED_SYNC_RATE_HZ: ClassVar[float] = float("inf")
    """
    Assign this to :attr:`sync_rate_hz` to sync on every single call, i.e. to not throttle the
    *sim → world* direction at all: since ``1 / sync_rate_hz`` is then exactly ``0.0``, the
    "less than 1 / sync_rate_hz seconds elapsed" skip condition in :meth:`_sim_to_world` can
    never trigger. Distinct from ``sync_rate_hz <= 0``, which disables that direction entirely.
    """

    sync_rate_hz: float = 30
    """
    Throttle (in wall-clock Hz) for the *sim → world* direction: how often
    :meth:`_sim_to_world` is allowed to pull ``_mj_data.qpos`` back into
    ``world.state`` from the physics thread. ``_sim_to_world`` is invoked
    after every ``mj_step``, but a call is skipped if less than
    ``1 / sync_rate_hz`` seconds have elapsed since the last successful sync.

    Set ``<= 0`` to **disable the sim → world direction entirely**: no qpos
    values are pulled back, so ``world.state`` will not reflect joint motion
    produced by the simulator (gravity, contacts, actuator dynamics, etc.).
    The opposite *world → sim* direction (driven by ``_on_state_change``) is
    independent of this setting and continues to push ``world.state`` changes
    into MuJoCo regardless. Set to :attr:`UNTHROTTLED_SYNC_RATE_HZ` for the
    opposite extreme: sync on every call, with no throttling at all.
    """

    _last_sync_time: float = field(init=False, default=0.0, repr=False)

    _sent_controls: dict[str, float] = field(
        init=False, default_factory=dict, repr=False
    )
    """
    The control input last handed to each actuator, by the actuator's name, so that
    only a changed one is handed over again.
    """

    _position_set_points: dict[UUID, float] = field(
        init=False, default_factory=dict, repr=False
    )
    """
    The position each position servo is commanded to, by the id of its degree of
    freedom. The world holds the position the physics measures instead, so the two
    drift apart while an obstacle holds the joint back.
    """

    walking_actuator_names: set[str] = field(init=False, default_factory=set)
    """
    The names of the actuators a walking controller drives inside the simulation, which
    the world therefore never commands.
    """

    def __post_init__(self):
        super().__post_init__()
        self.simulator.read_data_from_simulator = self._sim_to_world

    def _resolve_qpos_address(self, *, connection: Connection) -> int | None:
        """
        Resolve the qpos address for the MuJoCo joint backing ``connection``,
        or ``None`` if the joint is not present in the model.
        """
        mj_model = self.simulator._mj_model
        joint_id = mujoco.mj_name2id(
            mj_model,
            mujoco.mjtObj.mjOBJ_JOINT,
            self.element_names.element_name(entity=connection),
        )
        if joint_id == -1:
            return None
        return mj_model.jnt_qposadr[joint_id]

    @staticmethod
    def _make_pose_matrix(
        *, xyz: numpy.ndarray, rotation_matrix: numpy.ndarray
    ) -> numpy.ndarray:
        """
        Build a 4×4 homogeneous pose matrix from a translation and a 3×3
        rotation matrix.
        """
        pose = numpy.eye(4)
        pose[:3, 3] = xyz
        pose[:3, :3] = rotation_matrix
        return pose

    @staticmethod
    def _decompose_pose_matrix(
        *,
        pose: numpy.ndarray,
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """
        Decompose a 4×4 homogeneous pose matrix into ``(xyz, quat_xyzw)``.
        """
        xyz = pose[:3, 3]
        quat_xyzw = Rotation.from_matrix(pose[:3, :3]).as_quat()
        return xyz, quat_xyzw

    def _joint_backed_connections(self) -> Iterator[JointBackedConnection]:
        """
        Yield every connection that a MuJoCo joint can be synced with, paired
        with the qpos address of that joint.

        Fixed connections carry no DoFs, and a connection that does not resolve
        to a joint is not in the compiled model, so neither has anything to
        sync. Both sync directions walk the same set, so they share this.
        """
        for connection in self._world.connections:
            if isinstance(connection, FixedConnection):
                continue
            qpos_address = self._resolve_qpos_address(connection=connection)
            if qpos_address is None:
                continue
            yield JointBackedConnection(
                connection=connection, qpos_address=qpos_address
            )

    @staticmethod
    def _warn_unsupported_connection(*, direction: str, connection: Connection) -> None:
        """
        Report a connection that has a MuJoCo joint but no sync implementation.

        :param direction: Which way the sync was going, for the message.
        :param connection: The connection that could not be synced.
        """
        logger.warning(
            "%s sync: unsupported connection type %s for joint %s; skipping",
            direction,
            type(connection).__name__,
            connection.name.name,
        )

    def _read_connections_from_qpos(self) -> bool:
        """
        Copy ``_mj_data.qpos`` into ``world.state`` for every joint-backed
        connection.

        Held under ``_model_lock`` so the whole pull sees one coherent
        post-step state rather than a mixture of poses from either side of an
        ``mj_step`` running on the physics thread.

        :return: Whether any connection was read.
        """
        changed = False
        with self.simulator._model_lock:
            mimic_qpos_addresses = self._mimic_qpos_addresses()
            for joint_backed in self._joint_backed_connections():
                connection = joint_backed.connection
                match connection:
                    case Connection6DoF():
                        self._read_6dof_from_qpos(
                            connection=connection,
                            qpos_address=joint_backed.qpos_address,
                        )
                        changed = True
                    case ActiveConnection1DOF():
                        if joint_backed.qpos_address in mimic_qpos_addresses:
                            continue
                        self._read_1dof_from_qpos(
                            connection=connection,
                            qpos_address=joint_backed.qpos_address,
                        )
                        changed = True
                    case _:
                        self._warn_unsupported_connection(
                            direction="sim→world", connection=connection
                        )
            changed = self._read_measured_positions() or changed
        return changed

    def _mimic_qpos_addresses(self) -> set[int]:
        """
        :return: The qpos address of every joint that a MuJoCo equality couples to
            another joint of the same degree of freedom. Such a joint only follows the
            other one, which measures the degree of freedom's position.
        """
        model = self.simulator._mj_model
        degree_of_freedom_id_by_qpos_address = {
            joint_backed.qpos_address: joint_backed.connection.raw_dof.id
            for joint_backed in self._joint_backed_connections()
            if isinstance(joint_backed.connection, ActiveConnection1DOF)
        }
        mimic_qpos_addresses = set()
        for equality in range(model.neq):
            if (
                model.eq_type[equality] != mujoco.mjtEq.mjEQ_JOINT
                or model.eq_obj2id[equality] == -1
            ):
                continue
            mimic_address = model.jnt_qposadr[model.eq_obj1id[equality]]
            followed_address = model.jnt_qposadr[model.eq_obj2id[equality]]
            mimic_degree_of_freedom = degree_of_freedom_id_by_qpos_address.get(
                mimic_address
            )
            if mimic_degree_of_freedom is not None and (
                mimic_degree_of_freedom
                == degree_of_freedom_id_by_qpos_address.get(followed_address)
            ):
                mimic_qpos_addresses.add(int(mimic_address))
        return mimic_qpos_addresses

    def _read_measured_positions(self) -> bool:
        """
        Copy into ``world.state`` the positions the simulation measures beyond those of
        the joints named after their connections, such as a drive's odometry.

        :return: Whether any position was read.
        """
        changed = False
        state = self._world.state
        for connection in self._world.connections:
            measured_positions = MujocoConnectionJoints.from_connection(
                connection=connection,
                world=self._world,
                element_names=self.element_names,
            ).measured_positions(simulator=self.simulator)
            for degree_of_freedom, position in measured_positions.items():
                state[degree_of_freedom.id].position = position
                changed = True
        return changed

    def _write_connections_to_qpos(
        self,
        *,
        positions: NDArray[numpy.float64],
        previous_positions: NDArray[numpy.float64],
    ) -> None:
        """
        Push ``world.state`` into ``_mj_data.qpos`` for every joint-backed
        connection whose DoF values differ from ``previous_positions``. A joint
        without an actuator outside the robots, such as a door hinge, is left to the
        physics: the next read back replaces the position the world gives it.

        :param positions: The current ``world.state`` positions.
        :param previous_positions: The positions as of the last notification,
            used to find what changed. Must be the same length as ``positions``.
        """
        state_index = self._world.state._index
        actuator_name_by_dof_id = self._actuator_names_by_degree_of_freedom()
        robot_bodies = self._world.robot_body_to_robot_mapping
        # The integrator overwrites a qpos write that lands mid-step, so the write holds
        # the model lock, taken inside the world lock in the order modify_world uses.
        with self.simulator._model_lock:
            for joint_backed in self._joint_backed_connections():
                connection = joint_backed.connection
                match connection:
                    case Connection6DoF():
                        self._write_6dof_to_qpos(
                            connection=connection,
                            qpos_address=joint_backed.qpos_address,
                            positions=positions,
                            previous_positions=previous_positions,
                            state_index=state_index,
                        )
                    case ActiveConnection1DOF():
                        # An actuated joint is commanded by
                        # :meth:`_command_actuators` instead.
                        if connection.raw_dof.id in actuator_name_by_dof_id:
                            continue
                        if connection.child not in robot_bodies:
                            continue
                        self._write_1dof_to_qpos(
                            connection=connection,
                            qpos_address=joint_backed.qpos_address,
                            positions=positions,
                            previous_positions=previous_positions,
                            state_index=state_index,
                        )
                    case _:
                        self._warn_unsupported_connection(
                            direction="world→sim", connection=connection
                        )
            self._move_position_set_points(
                positions=positions, previous_positions=previous_positions
            )
            self._command_actuators()

    def _move_position_set_points(
        self,
        *,
        positions: NDArray[numpy.float64],
        previous_positions: NDArray[numpy.float64],
    ) -> None:
        """
        Move the set point of every position servo by as much as the world's position of
        its degree of freedom was commanded to move since the last notification.

        :param positions: The current ``world.state`` positions.
        :param previous_positions: The positions as of the last notification.
        """
        state_index = self._world.state._index
        for actuator in self._world.actuators:
            if not isinstance(actuator, PositionServo):
                continue
            [degree_of_freedom] = actuator.dofs
            index = state_index[degree_of_freedom.id]
            set_point = self._position_set_points.get(
                degree_of_freedom.id, previous_positions[index]
            )
            self._position_set_points[degree_of_freedom.id] = float(
                set_point + positions[index] - previous_positions[index]
            )

    def _actuator_names_by_degree_of_freedom(self) -> dict[Any, str]:
        """
        :return: The name of the actuator driving each actuated degree of freedom, by
            the degree of freedom's id.
        """
        return {
            degree_of_freedom.id: self.element_names.element_name(entity=actuator)
            for actuator in self._world.actuators
            for degree_of_freedom in actuator.dofs
        }

    def _actuator_controls(self) -> dict[str, float]:
        """
        :return: The control input of every actuator, by its name, as the realisation
            of the connection moving its degree of freedom works it out from the
            actuator's set point, and of every actuator a realisation builds itself. A
            position servo is controlled by :meth:`_position_servo_control`.
        """
        connection_by_dof_id = {
            degree_of_freedom.id: connection
            for connection in self._world.connections
            for degree_of_freedom in connection.dofs
        }
        controls = {}
        for actuator in self._world.actuators:
            [degree_of_freedom] = actuator.dofs
            if isinstance(actuator, PositionServo):
                controls[self.element_names.element_name(entity=actuator)] = (
                    self._position_servo_control(servo=actuator)
                )
                continue
            connection = connection_by_dof_id.get(degree_of_freedom.id)
            controls[self.element_names.element_name(entity=actuator)] = (
                actuator.set_point
                if connection is None
                else MujocoConnectionJoints.from_connection(
                    connection=connection,
                    world=self._world,
                    element_names=self.element_names,
                ).control_of(actuator=actuator)
            )
        for connection in self._world.connections:
            controls.update(
                MujocoConnectionJoints.from_connection(
                    connection=connection,
                    world=self._world,
                    element_names=self.element_names,
                ).own_actuator_controls()
            )
        return controls

    def _position_servo_control(self, *, servo: PositionServo) -> float:
        """
        :param servo: A position servo of the world.
        :return: The control input that makes `servo` push its joint towards its entry
            in :attr:`_position_set_points` and, by the damping of its gains, towards the
            velocity the world commands, so the joint follows a moving set point without
            trailing behind it.
        """
        [degree_of_freedom] = servo.dofs
        set_point = self._position_set_points.setdefault(
            degree_of_freedom.id, servo.set_point
        )
        commanded_velocity = self._world.state[degree_of_freedom.id].velocity
        return float(
            set_point + servo.gains.damping / servo.gains.stiffness * commanded_velocity
        )

    def _command_actuators(self) -> None:
        """
        Hand every actuator whose control input changed its new one, instead of writing
        the world's positions into ``qpos``: a position servo's joint then reaches its
        set point through the actuator's own dynamics, as fast and as hard as its gains
        allow, rather than being teleported there, and a velocity servo's joint moves
        at its set point.
        """
        for actuator_name, control in self._actuator_controls().items():
            if actuator_name in self.walking_actuator_names:
                continue
            if self._sent_controls.get(actuator_name) == control:
                continue
            self.simulator.set_actuator_control(
                actuator_name=actuator_name, value=control
            )
            self._sent_controls[actuator_name] = control

    def command_actuators_from_world_state(self) -> None:
        """
        Hand every actuator the control input the world currently commands it to.

        A freshly reset simulation leaves every control input at zero, which would
        send a position servo's joint rushing towards the origin the moment the
        physics starts. Every position servo's set point restarts at the position the
        world holds for its joint.
        """
        self._sent_controls.clear()
        self._position_set_points.clear()
        self._command_actuators()

    @property
    def servo_commands(self) -> MujocoServoCommands:
        """
        A copy of what the actuators are commanded to now.
        """
        return MujocoServoCommands(
            position_set_points=dict(self._position_set_points),
            sent_controls=dict(self._sent_controls),
        )

    def restore_world_state(
        self,
        *,
        world_state: NDArray[numpy.float64],
        servo_commands: MujocoServoCommands,
    ) -> None:
        """
        Put the world back to an earlier state and the actuators back to what they were
        commanded to then, without pushing that state into the simulator.

        :param world_state: The world's state, one row per member of
            :class:`Derivatives`, one column per degree of freedom.
        :param servo_commands: What the actuators were commanded to at that state.
        """
        with self._world._world_lock:
            self._state_callback.pause()
            try:
                for row in Derivatives:
                    self._world.state.set_derivative(
                        derivative=row, new_state=world_state[row]
                    )
                self._world.notify_state_change()
                self._state_callback.update_previous_world_state()
            finally:
                self._state_callback.resume()
            self._position_set_points = dict(servo_commands.position_set_points)
            self._sent_controls = dict(servo_commands.sent_controls)

    def _read_6dof_from_qpos(
        self, *, connection: Connection6DoF, qpos_address: int
    ) -> None:
        """
        Copy a 6DoF MuJoCo free-joint qpos block into ``world.state`` for
        ``connection``.

        :param connection: The 6DoF connection whose DoFs are written.
        :param qpos_address: Index of the free joint's 7-value qpos block.
        """
        mj_data = self.simulator._mj_data
        state = self._world.state

        xyz = mj_data.qpos[qpos_address : qpos_address + 3]
        qwxyz = mj_data.qpos[qpos_address + 3 : qpos_address + 7]

        mj_T_world = self._make_pose_matrix(
            xyz=xyz,
            rotation_matrix=Rotation.from_quat(
                qwxyz.tolist(), scalar_first=True
            ).as_matrix(),
        )
        parent_T_conn = connection.parent_T_connection_expression.to_np()
        conn_T_child = (
            HomogeneousTransformationMatrix3Dimensional.invert_numeric_matrix(
                f1_T_f2=parent_T_conn
            )
            @ mj_T_world
        )
        dof_xyz, dof_quat_xyzw = self._decompose_pose_matrix(pose=conn_T_child)

        state[connection.x.id].position = float(dof_xyz[0])
        state[connection.y.id].position = float(dof_xyz[1])
        state[connection.z.id].position = float(dof_xyz[2])
        state[connection.qw.id].position = float(dof_quat_xyzw[3])
        state[connection.qx.id].position = float(dof_quat_xyzw[0])
        state[connection.qy.id].position = float(dof_quat_xyzw[1])
        state[connection.qz.id].position = float(dof_quat_xyzw[2])

    def _read_1dof_from_qpos(
        self, *, connection: ActiveConnection1DOF, qpos_address: int
    ) -> None:
        """
        Copy a single MuJoCo qpos slot into ``world.state`` for ``connection``.

        :param connection: The 1DoF connection whose DoF is written.
        :param qpos_address: Index of the joint's single qpos slot.
        """
        self._world.state[connection.raw_dof.id].position = float(
            self.simulator._mj_data.qpos[qpos_address]
        )

    def _sim_to_world(self) -> None:
        """
        Copy ``_mj_data.qpos`` back into ``world.state``.

        Called by :meth:`physics_simulators.base_simulator.BaseSimulator.step`
        on the physics thread after every ``mj_step``. Throttled to
        ``sync_rate_hz`` wall-clock Hz. The sibling state-change callback is
        paused across the write so our own ``notify_state_change`` does not
        echo back into :meth:`_on_state_change`.

        The whole pull runs under ``World._world_lock``. ``WorldState`` takes
        that lock per accessor, so holding it only for the individual writes
        would let a writer thread land in the middle of this pull: the pose it
        just wrote gets overwritten here with the pre-write qpos values, and
        the notification that would have pushed that pose into MuJoCo is
        swallowed by the ``pause()`` below. The write is then lost without a
        trace, because the closing ``update_previous_world_state`` rebases the
        diff baseline onto what this pull just wrote. ``_world_lock`` is the
        outermost lock in the codebase -- ``modify_world`` takes it before the
        simulator's ``_model_lock`` -- so acquiring it here preserves that
        order.
        """
        if self.sync_rate_hz <= 0:
            return
        now = time.time()
        if now - self._last_sync_time < 1.0 / self.sync_rate_hz:
            return
        self._last_sync_time = now
        self.read_simulation_into_world()

    def read_simulation_into_world(self) -> None:
        """
        Copy ``_mj_data.qpos`` back into ``world.state`` now, whatever
        :attr:`sync_rate_hz` says, as :meth:`_sim_to_world` does once its throttle
        lets it.
        """
        with self._world._world_lock:
            self._state_callback.pause()
            try:
                if self._read_connections_from_qpos():
                    self._world.notify_state_change()
                    self._state_callback.update_previous_world_state()
            finally:
                # Always resume: a callback left paused by an exception would
                # silently disable the world -> sim direction for the rest of
                # the run.
                self._state_callback.resume()

    def _write_6dof_to_qpos(
        self,
        *,
        connection: Connection6DoF,
        qpos_address: int,
        positions: numpy.ndarray,
        previous_positions: numpy.ndarray,
        state_index: dict[Any, int],
    ) -> None:
        """
        Push the 6DoF world state for ``connection`` into the MuJoCo qpos
        block at ``qpos_address``. No-op if the DoF values match the previous
        snapshot within tolerance.

        :param connection: The 6DoF connection whose pose is pushed.
        :param qpos_address: Index of the free joint's 7-value qpos block.
        :param positions: The current ``world.state`` positions.
        :param previous_positions: The positions as of the last notification,
            compared against ``positions`` to decide whether to write.
        :param state_index: Maps a DoF id to its column in those two arrays.
        """
        ix = state_index[connection.x.id]
        iy = state_index[connection.y.id]
        iz = state_index[connection.z.id]
        iqx = state_index[connection.qx.id]
        iqy = state_index[connection.qy.id]
        iqz = state_index[connection.qz.id]
        iqw = state_index[connection.qw.id]

        dof_indices = [ix, iy, iz, iqx, iqy, iqz, iqw]
        if numpy.allclose(
            positions[dof_indices],
            previous_positions[dof_indices],
            atol=1e-4,
            rtol=1e-4,
        ):
            return

        conn_T_child = self._make_pose_matrix(
            xyz=numpy.array([positions[ix], positions[iy], positions[iz]]),
            rotation_matrix=Rotation.from_quat(
                [positions[iqx], positions[iqy], positions[iqz], positions[iqw]]
            ).as_matrix(),
        )
        parent_T_conn = connection.parent_T_connection_expression.to_np()
        mj_xyz, mj_quat_xyzw = self._decompose_pose_matrix(
            pose=parent_T_conn @ conn_T_child
        )

        mj_data = self.simulator._mj_data
        mj_data.qpos[qpos_address + 0] = mj_xyz[0]
        mj_data.qpos[qpos_address + 1] = mj_xyz[1]
        mj_data.qpos[qpos_address + 2] = mj_xyz[2]
        mj_data.qpos[qpos_address + 3] = mj_quat_xyzw[3]
        mj_data.qpos[qpos_address + 4] = mj_quat_xyzw[0]
        mj_data.qpos[qpos_address + 5] = mj_quat_xyzw[1]
        mj_data.qpos[qpos_address + 6] = mj_quat_xyzw[2]

    def _write_1dof_to_qpos(
        self,
        *,
        connection: ActiveConnection1DOF,
        qpos_address: int,
        positions: numpy.ndarray,
        previous_positions: numpy.ndarray,
        state_index: dict[Any, int],
    ) -> None:
        """
        Push the 1DoF world state for ``connection`` into the MuJoCo qpos slot
        at ``qpos_address``. No-op if the DoF value is unchanged.

        :param connection: The 1DoF connection whose value is pushed.
        :param qpos_address: Index of the joint's single qpos slot.
        :param positions: The current ``world.state`` positions.
        :param previous_positions: The positions as of the last notification,
            compared against ``positions`` to decide whether to write.
        :param state_index: Maps a DoF id to its column in those two arrays.
        """
        idx = state_index[connection.raw_dof.id]
        if positions[idx] == previous_positions[idx]:
            return
        self.simulator._mj_data.qpos[qpos_address] = positions[idx]

    def _on_state_change(self) -> None:
        """
        Push ``world.state`` into ``_mj_data.qpos`` for every connection whose
        DoF values changed since the last notification. Only non-fixed
        connections that resolve to a MuJoCo joint are pushed.

        Runs under ``World._world_lock`` so the diff against
        ``previous_world_state_data`` and the qpos writes it produces cannot be
        interleaved with :meth:`_sim_to_world` on the physics thread. Callers
        that mutate ``world.state`` already hold the lock, and it is reentrant,
        so this is free on that path.
        """
        with self._world._world_lock:
            positions = self._world.state.positions
            previous_positions = self._state_callback.previous_world_state_data

            if len(positions) != len(previous_positions):
                # Model shape changed since the last notification (e.g. a spawn
                # just added DoFs). The spawner already wrote the initial qpos
                # for the new entities; just rebase the diff and return.
                self._state_callback.update_previous_world_state()
                return

            self._write_connections_to_qpos(
                positions=positions, previous_positions=previous_positions
            )
            self._state_callback.update_previous_world_state()

    def stop(self):
        if "read_data_from_simulator" in self.simulator.__dict__:
            del self.simulator.read_data_from_simulator
        super().stop()


class MultiSim(ABC):
    """
    Class to handle the simulation of a world using the simulator.
    """

    simulator_class: ClassVar[type[BaseSimulator]]
    """
    The class of the simulator to use.
    """

    synchronizer_class: ClassVar[type[MultiSimSynchronizer]]
    """
    The class of the MultiSimSynchronizer to use.
    """

    builder_class: ClassVar[type[MultiSimBuilder]]
    """
    The class of the MultiSimBuilder to use.
    """

    world: World
    """
    The simulated world.
    """

    simulator: BaseSimulator
    """
    The simulator instance.
    """

    synchronizer: MultiSimSynchronizer
    """
    The MultiSimSynchronizer instance.
    """

    file_path: Path
    """
    The file the world is saved to for the simulator to load.
    """

    _scene_directory: tempfile.TemporaryDirectory | None
    """
    The temporary directory holding the scene file and its assets when no file path was
    given, removed together with this simulation; ``None`` otherwise.
    """

    def __init__(
        self,
        world: World,
        headless: bool = False,
        step_size: float = 1e-3,
        file_path: Path | None = None,
        **kwargs,
    ):
        """
        Initializes the MultiSim class.

        :param world: The world to simulate.
        :param headless: Whether to run the simulation in headless mode.
        :param step_size: The step size for the simulation.
        :param file_path: The file to save the world to. If not given, every simulation
            saves its world to its own temporary directory, so that simulations built at
            the same time, e.g. by parallel test workers, never overwrite each other's
            scene.
        """
        self.world = world
        if file_path is None:
            self._scene_directory = tempfile.TemporaryDirectory(
                prefix=f"{type(self).__name__.lower()}_"
            )
            file_path = Path(self._scene_directory.name) / "scene.xml"
        else:
            self._scene_directory = None
        self.file_path = Path(file_path)
        builder = self.builder_class()
        builder.build_world(world=world, file_path=str(self.file_path))
        self.simulator = self.simulator_class(
            file_path=str(self.file_path),
            _headless=headless,
            _step_size=step_size,
            config=kwargs,
        )
        self.synchronizer = self.synchronizer_class(
            _world=world,
            simulator=self.simulator,
            element_names=builder.element_names,
        )

    def start_simulation(
        self, *, constraints: SimulatorConstraints | None = None
    ) -> None:
        """
        Starts the simulation. This will start one physics simulation thread and render it at 60Hz.

        :param constraints: The constraints to apply to the simulation.
        """
        assert self.simulator.state != SimulatorState.RUNNING, (
            "Simulation is already running."
        )
        self.simulator.start(constraints=constraints)

    def stop_simulation(self):
        """
        Stops the simulation. This will stop the physics simulation and the rendering.
        """
        self.synchronizer.stop()
        self.simulator.stop()

    def pause_simulation(self):
        """
        Pauses the simulation. This will pause the physics simulation but not the rendering.
        """
        if self.simulator.state != SimulatorState.PAUSED:
            self.simulator.pause()

    def unpause_simulation(self):
        """
        Unpauses the simulation. This will unpause the physics simulation.
        """
        if self.simulator.state == SimulatorState.PAUSED:
            self.simulator.unpause()

    def reset_simulation(self):
        """
        Resets the simulation. This will reset the physics simulation to the initial state.
        """
        self.simulator.reset()

    def is_running(self):
        return self.simulator.state == SimulatorState.RUNNING


@dataclass(kw_only=True)
class MujocoSimulationSnapshot:
    """
    One moment of a MuJoCo simulation and of the world it simulates, from which
    :meth:`MujocoSim.restore_snapshot` lets the simulation continue again.
    """

    physics_state: NDArray[numpy.float64]
    """
    The simulator's integration state: positions, velocities, controls, simulated time
    and every other quantity the integrator carries from one step to the next, laid out
    as MuJoCo's ``mjSTATE_INTEGRATION``.
    """

    world_state: NDArray[numpy.float64]
    """
    The world's state at that moment: one row per member of :class:`Derivatives`, one
    column per degree of freedom.
    """

    servo_commands: MujocoServoCommands
    """
    What the actuators were commanded to at that moment.
    """


class MujocoSim(MultiSim):
    """
    Simulates a world in MuJoCo.
    """

    simulator_class: ClassVar[type[BaseSimulator]] = MujocoSimulator
    synchronizer_class: ClassVar[type[MultiSimSynchronizer]] = MujocoSynchronizer
    builder_class: ClassVar[type[MultiSimBuilder]] = MujocoBuilder
    simulator: MujocoSimulator
    synchronizer: MujocoSynchronizer

    walking: list[MujocoWalking]
    """
    Every robot walking on legs in a simulation started with
    :meth:`start_stepped_simulation`.
    """

    walking_mode: PhysicalBaseMode
    """
    How the base of every robot that walks on legs is moved.
    """

    def __init__(
        self,
        *args: Any,
        walking_mode: PhysicalBaseMode = PhysicalBaseMode.WALKING,
        **kwargs: Any,
    ) -> None:
        """
        :param walking_mode: How the base of every robot that walks on legs is moved.
        """
        super().__init__(*args, **kwargs)
        self.walking = []
        self.walking_mode = walking_mode

    def start_stepped_simulation(self) -> None:
        """
        Start the simulation without a physics thread: the physics advances only in
        :meth:`step_simulation`, so a controller can drive the world between steps, in
        lockstep with the physics, and reads the world back at the end of every step
        rather than at the synchronizer's throttled rate. The physics substeps of one
        step are not copied into the world one by one, since nothing reads the world
        between them.

        Every servo is handed the position its joint currently holds in the world, so
        nothing rushes towards zero the moment the physics starts. A robot that walks stands in its walking
        controller's standing posture, see :class:`MujocoWalking`; unless
        :attr:`walking_mode` walks it all the time, it is held where it stood still once
        its controller balanced it there. A fixed one is held where it is built, in the
        posture the world gives its legs.

        :raises SimulationAlreadyRunningError: If the simulation is already running.
        """
        if self.simulator.state == SimulatorState.RUNNING:
            raise SimulationAlreadyRunningError(world_name=self.world.root.name.name)
        self.synchronizer.sync_rate_hz = MujocoSynchronizer.UNTHROTTLED_SYNC_RATE_HZ
        self.simulator.start(simulate_in_thread=False, render_in_thread=False)
        self.walking = self._create_walking()
        for walking in self.walking:
            if self.walking_mode is PhysicalBaseMode.FIXED:
                walking.hold()
                continue
            walking.stand()
            self.synchronizer.walking_actuator_names |= set(
                walking.driven_actuator_names.values()
            )
            if self.walking_mode is PhysicalBaseMode.WALK_THEN_FIX:
                self._stand_until_held(walking=walking)
        self.synchronizer.command_actuators_from_world_state()
        if self.walking:
            self.synchronizer.read_simulation_into_world()

    def _stand_until_held(self, *, walking: MujocoWalking) -> None:
        """
        Let a robot stand on its legs, balanced by its controller, until its base stood
        still and is held, see :meth:`MujocoWalking.hold_when_still`.

        :param walking: The robot.
        """
        self.synchronizer.command_actuators_from_world_state()
        while not walking.hold_when_still():
            walking.control_when_due()
            self.simulator.step()
        self.synchronizer.read_simulation_into_world()

    @property
    def walking_actuator_names(self) -> set[str]:
        """
        :return: The names of the actuators a walking controller drives, whose joints
            keep moving while the robot stands.
        """
        return self.synchronizer.walking_actuator_names

    def _create_walking(self) -> list[MujocoWalking]:
        """
        :return: A walking robot with a new controller for every drive whose robot walks.
        """
        walking = []
        for connection in self.world.connections:
            if not isinstance(connection, WheeledDrive):
                continue
            drive = MujocoConnectionJoints.from_connection(
                connection=connection,
                world=self.world,
                element_names=self.synchronizer.element_names,
            )
            controller_type = drive.walking_controller_type
            if controller_type is None:
                continue
            walking.append(
                MujocoWalking(
                    controller=controller_type(),
                    drive=drive,
                    simulator=self.simulator,
                    mode=self.walking_mode,
                )
            )
        return walking

    def walking_robot_rooted_at(
        self, *, root: KinematicStructureEntity
    ) -> MujocoWalking:
        """
        :param root: The root of a robot that walks on legs in this simulation.
        :return: The robot's walking.
        :raises NotAWalkingRobotError: If no robot of this simulation that walks has
            that root.
        """
        for walking in self.walking:
            if walking.drive.connection.child is root:
                return walking
        raise NotAWalkingRobotError(root_name=str(root.name))

    def step_simulation(self, *, duration: timedelta) -> None:
        """
        Advance the physics of a simulation started with
        :meth:`start_stepped_simulation`, read where it ended back into the world and
        refresh the viewer.

        :param duration: How much simulated time to advance.
        :raises SimulationNotStartedError: If the simulation is not running.
        """
        if self.simulator.state != SimulatorState.RUNNING:
            raise SimulationNotStartedError(world_name=self.world.root.name.name)
        for _ in range(round(duration.total_seconds() / self.simulator.step_size)):
            for walking in self.walking:
                walking.control_when_due()
            self.simulator.step()
        self.synchronizer.read_simulation_into_world()
        self.simulator.render()

    def take_snapshot(self) -> MujocoSimulationSnapshot:
        """
        :return: The current moment of the simulation and its world, for
            :meth:`restore_snapshot` to continue from later.
        """
        with self.world._world_lock, self.simulator._model_lock:
            physics_state = numpy.empty(self._physics_state_size)
            mujoco.mj_getState(
                self.simulator._mj_model,
                self.simulator._mj_data,
                physics_state,
                mujoco.mjtState.mjSTATE_INTEGRATION,
            )
            return MujocoSimulationSnapshot(
                physics_state=physics_state,
                world_state=numpy.stack(
                    [
                        self.world.state.get_derivative(derivative=row)
                        for row in Derivatives
                    ]
                ),
                servo_commands=self.synchronizer.servo_commands,
            )

    def restore_snapshot(self, *, snapshot: MujocoSimulationSnapshot) -> None:
        """
        Put the simulation and its world back to the moment of a snapshot, so that the
        physics continues from there exactly as it did after the snapshot was taken.

        :param snapshot: A snapshot taken of this simulation by :meth:`take_snapshot`.
        :raises SnapshotDoesNotFitSimulationError: If the snapshot was taken of a
            simulation built from a different world.
        """
        if snapshot.physics_state.shape != (
            self._physics_state_size,
        ) or snapshot.world_state.shape != (len(Derivatives), len(self.world.state)):
            raise SnapshotDoesNotFitSimulationError(
                world_name=self.world.root.name.name
            )
        with self.world._world_lock:
            self.synchronizer.restore_world_state(
                world_state=snapshot.world_state,
                servo_commands=snapshot.servo_commands,
            )
            with self.simulator._model_lock:
                mujoco.mj_setState(
                    self.simulator._mj_model,
                    self.simulator._mj_data,
                    snapshot.physics_state,
                    mujoco.mjtState.mjSTATE_INTEGRATION,
                )
                mujoco.mj_forward(self.simulator._mj_model, self.simulator._mj_data)

    @property
    def _physics_state_size(self) -> int:
        """
        The number of values in the simulator's integration state.
        """
        return mujoco.mj_stateSize(
            self.simulator._mj_model, mujoco.mjtState.mjSTATE_INTEGRATION
        )
