"""
The exceptions raised across the semantic digital twin.
"""

from __future__ import annotations, absolute_import

# %% Imports
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from uuid import UUID

import mujoco
from typing_extensions import TYPE_CHECKING, Callable, Any

from krrood.adapters.exceptions import UntrackedObjectError
from krrood.exceptions import DataclassException
from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.datastructures.definitions import JointStateType
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName

if TYPE_CHECKING:
    from krrood_spatial_math.spatial_types import ScrewAxis
    from semantic_digital_twin.semantic_annotations.semantic_relationship import (
        IsSemanticRelationship,
    )
    from semantic_digital_twin.input_synchronization import InputSynchronizer
    from semantic_digital_twin.semantic_annotations.mixins import (
        HasRootBody,
        HasSupportingSurface,
    )
    from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
    from semantic_digital_twin.grasping.object_relative_grasp import (
        ObjectRelativeGrasp,
    )
    from semantic_digital_twin.robots.robot_parts import (
        AbstractRobot,
        AbstractRobotPart,
        EndEffector,
    )
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.geometry import Scale
    from semantic_digital_twin.datastructures.scan_pattern import ScanPattern
    from semantic_digital_twin.world_description.world_entity import (
        Connection,
        SemanticAnnotation,
        WorldEntity,
        WorldEntityWithID,
        KinematicStructureEntity,
    )
    from krrood_spatial_math.point import Point
    from krrood_spatial_math.spatial_types import Vector3Dimensional
    from semantic_digital_twin.world_description.degree_of_freedom import (
        DegreeOfFreedomLimits,
        DegreeOfFreedom,
    )
    from semantic_digital_twin.world_description.world_modification import (
        WorldModelModificationBlock,
        WorldModification,
    )
    from semantic_digital_twin.collision_checking.collision_matrix import (
        CollisionCheck,
        CollisionRule,
    )


@dataclass(kw_only=True)
class NoJointStateWithType(DataclassException):
    """
    Raised when a JointState type is search which is not defined.
    """

    joint_state: JointStateType

    def error_message(self) -> str:
        return f"There is no JointState with the type: {self.joint_state}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class UnknownWorldModification(DataclassException):
    """
    Raised when an unknown world modification is attempted.
    """

    call: Callable
    kwargs: dict[str, Any]

    def error_message(self) -> str:
        call_name = getattr(self.call, "__name__", repr(self.call))
        return f"No WorldModification subclass is registered for the call '{call_name}' with kwargs {self.kwargs}."

    def suggest_correction(self) -> str:
        return (
            "make sure that world modifications are atomic and that every atomic modification is "
            "represented by exactly one subclass of WorldModelModification. "
            "This module might be incomplete, you can help by expanding it."
        )


@dataclass(kw_only=True)
class MismatchingIDsInWorldModification(DataclassException):
    """
    Raised when the UUIDs of a world modification during application are not consistent
    with the UUIDs assigned during initialization.
    """

    modification_type: type[WorldModification]

    original_uuids: list[UUID]
    """
    The original UUIDs of the Modification.
    """

    actual_uuids: list[UUID]
    """
    The actual UUIDs of the Modification.
    """

    def error_message(self) -> str:
        return (
            f"The world modification of type {self.modification_type.__name__} was initialized with the following UUIDs: {self.original_uuids}. "
            f"But during the application of those modifications, the UUIDs were {self.actual_uuids}. "
            f"Somehow the original UUIDs were overridden, which should not happen unless a user deliberately does so."
        )

    def suggest_correction(self) -> str:
        return (
            "if you are sure you did not override the UUIDs yourself, this may be an internal error in "
            "semantic_digital_twin. In that case, please open a bug report with a script reproducing the error."
        )


@dataclass(kw_only=True)
class LogicalError(DataclassException):
    """
    An error that happens due to mistake in the logical operation or usage of the API
    during runtime.
    """


@dataclass(kw_only=True)
class NegativeConnectionVelocity(DataclassException):
    """
    An error that happens when a negative velocity limit is provided for a connection.
    """

    connection_name: str | PrefixedName
    """
    The name of the connection for which the velocity limit is negative.
    """

    velocity: float
    """
    The negative velocity limit.
    """

    def error_message(self) -> str:
        return f"Velocity limit must be non-negative, got {self.velocity} for joint {self.connection_name}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class DofNotInWorldStateError(DataclassException, KeyError):
    """
    An exception raised when a degree of freedom is not found in the world's state
    dictionary.
    """

    dof_id: UUID

    def error_message(self) -> str:
        return f"Degree of freedom {self.dof_id} not found in world state."

    def suggest_correction(self) -> str:
        return (
            "did you possibly try to merge states of two different world models? "
            "States of two different worlds can only be merged if other._world.degrees_of_freedom "
            "is a subset of self._world.degrees_of_freedom."
        )


@dataclass(kw_only=True)
class IncorrectWorldStateValueShapeError(DataclassException, ValueError):
    """
    An exception raised when the shape of a value in the world's state dictionary is
    incorrect.
    """

    dof_id: UUID

    def error_message(self) -> str:
        return (
            f"Value for '{self.dof_id}' must be length-4 array (pos, vel, acc, jerk)."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class WrongWorldModelVersion(LogicalError):
    """
    Raised when a specific world model version is required.
    """

    expected_version: int
    actual_version: int

    def error_message(self) -> str:
        return (
            f"Expected world model version {self.expected_version}, but got {self.actual_version}. "
            f"The model version increments with every structural change (adding/removing bodies, "
            f"connections or degrees of freedom), so the world model changed since this object was created."
        )

    def suggest_correction(self) -> str:
        return "recreate whatever was derived from the old world model."


@dataclass(kw_only=True)
class NonMonotonicTimeError(LogicalError):
    """
    Raised when attempting to append a world state with a time that is not strictly
    greater than the last time.
    """

    last_time: float
    attempted_time: float

    def error_message(self) -> str:
        return f"Time must be strictly increasing. Last time: {self.last_time}, attempted time: {self.attempted_time}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class MismatchingCommandLengthError(DataclassException, ValueError):
    """
    An exception raised when the length of a command does not match the expected length.
    """

    expected_length: int
    actual_length: int

    def error_message(self) -> str:
        return f"Commands length {self.actual_length} does not match number of free variables {self.expected_length}."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class UsageError(LogicalError):
    """
    An exception raised when an incorrect usage of the API is encountered.
    """


@dataclass(kw_only=True)
class InvalidCameraResolutionError(UsageError):
    """
    Raised when a camera resolution cannot describe an image.
    """

    width: int
    """
    The invalid image width.
    """

    height: int
    """
    The invalid image height.
    """

    def error_message(self) -> str:
        return (
            "Camera resolution width and height must be positive, "
            f"got width={self.width} and height={self.height}."
        )

    def suggest_correction(self) -> str:
        return "provide positive width and height values."


@dataclass(kw_only=True)
class InvalidCameraFieldOfViewError(UsageError):
    """
    Raised when camera viewing angles cannot describe a projection.
    """

    horizontal_angle: float
    """
    Invalid horizontal viewing angle in radians.
    """

    vertical_angle: float
    """
    Invalid vertical viewing angle in radians.
    """

    def error_message(self) -> str:
        return (
            "Camera field-of-view angles must be between zero and pi radians, "
            f"got horizontal={self.horizontal_angle} and vertical={self.vertical_angle}."
        )

    def suggest_correction(self) -> str:
        return "provide positive viewing angles smaller than pi radians."


@dataclass(kw_only=True)
class InvalidCameraDistortionError(UsageError):
    """
    Raised when distortion coefficients do not match their model.
    """

    model: str
    """
    Distortion model whose coefficients are invalid.
    """

    reason: str
    """
    Reason the distortion value is invalid.
    """

    def error_message(self) -> str:
        return f"Invalid camera distortion model '{self.model}': {self.reason}."

    def suggest_correction(self) -> str:
        return "provide finite coefficients defined by the distortion model."


@dataclass(kw_only=True)
class InvalidPinholeCameraModelError(UsageError):
    """
    Raised when pinhole calibration parameters cannot describe an image.
    """

    reason: str
    """
    Reason the calibration is invalid.
    """

    def error_message(self) -> str:
        return f"Invalid pinhole camera model: {self.reason}."

    def suggest_correction(self) -> str:
        return "provide positive focal lengths and a principal point within the image."


@dataclass(kw_only=True)
class InvalidCameraRangeError(UsageError):
    """
    Raised when a camera distance interval is empty or negative.
    """

    minimum_distance: float
    """
    Invalid minimum distance in meters.
    """

    maximum_distance: float
    """
    Invalid maximum distance in meters.
    """

    def error_message(self) -> str:
        return (
            "Camera range requires a non-negative minimum below its maximum, "
            f"got minimum={self.minimum_distance} and maximum={self.maximum_distance}."
        )

    def suggest_correction(self) -> str:
        return "provide an ordered, non-negative distance interval."


@dataclass(kw_only=True)
class ROSNodeNotRegisteredError(UsageError, RuntimeError):
    """
    Raised when shared ROS node access is requested before registration.
    """

    def error_message(self) -> str:
        return "No shared ROS node is registered in this process."

    def suggest_correction(self) -> str:
        return (
            "register the application-owned ROS node before constructing components "
            "that require ROS access. Please check out the ROSNodeRegistry class and its register() method."
        )


@dataclass(kw_only=True)
class WorldValidationError(LogicalError):
    """
    Raised when the world fails validation, e.g., when the kinematic structure is not a
    tree.
    """

    world: World
    """
    The world that failed validation.
    """


@dataclass(kw_only=True)
class WorldIsNotATreeError(WorldValidationError):
    """
    Raised when the kinematic structure of the world is not a tree during validation.
    """

    def error_message(self) -> str:
        return (
            f"The world is not a tree: found {len(self.world.kinematic_structure_entities)} kinematic "
            f"structure entities but {len(self.world.connections)} connections."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class PartiallyAppliedWorldModificationError(WorldValidationError):
    """
    Raised when an exception escapes a modification block after the block already
    changed the world.

    The changes stay in the world, but they are neither in its modification history nor
    published, so copies and synchronized worlds no longer match it.

    .. warning::
        This always signals a bug, never a condition to handle.
    """

    cause: Exception
    """
    The exception that escaped the modification block.
    """

    applied_modifications: WorldModelModificationBlock
    """
    The modifications the block applied to the world before the exception.
    """

    @classproperty
    def issue_tracker_url(cls) -> str:
        """
        :return: Where to report a failed modification block.
        """
        return "https://github.com/cram2/cognitive_robot_abstract_machine/issues"

    def error_message(self) -> str:
        applied_modification_types = ", ".join(
            type(modification).__name__ for modification in self.applied_modifications
        )
        return (
            f"A modification block raised {type(self.cause).__name__}: {self.cause}\n"
            f"It had already applied {len(self.applied_modifications)} "
            f"modification(s): {applied_modification_types}. They stay in the world but "
            f"are not in its modification history and were not published, so copies and "
            f"synchronized worlds no longer match {self.world}"
        )

    def suggest_correction(self) -> str:
        return (
            f"this is a bug, not a condition to handle: a modification block must not "
            f"raise. Find where the cause above was raised and fix it there; if the "
            f"mistake is not in your code, or you cannot tell, report it at "
            f"{self.issue_tracker_url} with this traceback."
        )


@dataclass(kw_only=True)
class InsufficientModificationHistoryError(WorldValidationError):
    """
    Raised when attempting to roll back more modification blocks than the world's
    history contains.
    """

    requested_count: int
    """
    The number of modification blocks that were requested to be rolled back.
    """

    available_count: int
    """
    The number of modification blocks actually available in the world's history.
    """

    def error_message(self) -> str:
        return (
            f"Cannot roll back {self.requested_count} modification block(s): the "
            f"world's history only contains {self.available_count}."
        )

    def suggest_correction(self) -> str:
        return "reduce the requested count to at most the number of available modification blocks."


@dataclass(kw_only=True)
class InvalidRollbackVersionError(WorldValidationError):
    """
    Raised when attempting to roll back to a version the world has not (yet) reached.
    """

    target_version: int
    """
    The version that was requested.
    """

    current_version: int
    """
    The version the world is currently at.
    """

    def error_message(self) -> str:
        return (
            f"Cannot roll back to version {self.target_version}: the world is "
            f"currently at version {self.current_version}."
        )

    def suggest_correction(self) -> str:
        return "pass a version between 0 and the world's current version."


@dataclass(kw_only=True)
class RollbackBeforeClearError(WorldValidationError):
    """
    Raised when attempting to roll back to a version from before the world's history was
    last cleared, which the history no longer holds the modifications to restore.
    """

    target_version: int
    """
    The version that was requested.
    """

    version_at_last_clear: int
    """
    The version the world was at when its history was last cleared.
    """

    def error_message(self) -> str:
        return (
            f"Cannot roll back to version {self.target_version}: the world's history "
            f"was cleared at version {self.version_at_last_clear}, so no version up to "
            f"it can be restored."
        )

    def suggest_correction(self) -> str:
        return f"pass a version after {self.version_at_last_clear}."


@dataclass(kw_only=True)
class WorldMergedWithItselfError(UsageError):
    """
    Raised when a world is asked to merge itself into itself.
    """

    world: World
    """
    The world that was to be merged with itself.
    """

    def error_message(self) -> str:
        return f"Cannot merge the world {self.world} with itself."

    def suggest_correction(self) -> str:
        return "merge another world, or a copy of this one."


@dataclass(kw_only=True)
class WorldContainsOrphanedDegreeOfFreedom(WorldValidationError):
    """
    Raised when the kinematic structure of the world contains orphaned degrees of
    freedom during validation.
    """

    actual_dofs: set[DegreeOfFreedom]
    """
    The actual degrees of freedom used in connections.
    """

    def error_message(self) -> str:
        return (
            "self.degrees_of_freedom does not match the actual dofs used in connections. The orphaned degrees of freedom are: "
            f"{set(self.world.degrees_of_freedom) - self.actual_dofs}"
        )

    def suggest_correction(self) -> str:
        return "did you forget to call self.delete_orphaned_dofs()?"


@dataclass(kw_only=True)
class WorldEntityWithIDBelongsToAnotherWorld(WorldValidationError):
    """
    Raised when looking an id up in a world answers with an entity that reports
    belonging to a different world.

    A world's lookup tables are meant to hold only its own entities, so this means one
    was left registered here after being added elsewhere. Only a
    :class:`~semantic_digital_twin.world_description.world_entity.WorldEntityWithID` is
    looked up by id, which is why an entity without one cannot reach this.
    """

    world_entity: WorldEntityWithID
    """
    The entity that was found under this world but reports another one.
    """

    def error_message(self) -> str:
        return (
            f"Looking up id {self.world_entity.id} in world '{self.world.name}' returned "
            f"'{self.world_entity.name}', which belongs to world "
            f"'{self.world_entity._world.name if self.world_entity._world else None}'."
        )

    def suggest_correction(self) -> str:
        return (
            "The entity was left registered in this world after being added to another "
            "one; remove it from this world before adding it elsewhere."
        )


@dataclass(kw_only=True)
class WorldHasNoUniqueRootError(WorldValidationError):
    """
    Raised when a non-empty world has none or more than one root.
    """

    possible_roots: list[KinematicStructureEntity]
    """
    The kinematic structure entities without incoming connections that were found.
    """

    def error_message(self) -> str:
        return (
            f"A world must have exactly one root, but found {len(self.possible_roots)}: "
            f"{self.possible_roots}."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class CopiedWorldDiffersFromOriginalError(WorldValidationError):
    """
    Raised when deepcopying a world does not reproduce the original world's entities.
    """

    differing_entity_hashes: list[int]
    """
    Hashes of the entities that are only in the original world or only in the copy.
    """

    def error_message(self) -> str:
        return (
            f"Deepcopying the world changed its entity set; "
            f"{len(self.differing_entity_hashes)} entities differ between the original "
            f"and the copy (hashes: {self.differing_entity_hashes})."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NoControlledConnectionInChainError(UsageError):
    """
    Raised when the kinematic chain between two entities contains no controlled
    connection.
    """

    root: KinematicStructureEntity
    """
    The start of the chain.
    """

    tip: KinematicStructureEntity
    """
    The end of the chain.
    """

    def error_message(self) -> str:
        return (
            f"The chain between {self.root} and {self.tip} contains no controlled "
            f"connection."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class RobotPartBelongsToAnotherRobotError(UsageError):
    """
    Raised when a robot part refers to a robot other than the one that holds it.
    """

    robot_part: AbstractRobotPart
    """
    The robot part whose robot reference was checked.
    """

    robot: AbstractRobot
    """
    The robot that holds the part but is not referred to by it.
    """

    def error_message(self) -> str:
        return f"Robot part {self.robot_part} does not refer to robot {self.robot}."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class InvalidConnectionLimits(UsageError):
    """
    Raised when the lower limit is not less than the upper limit for a degree of
    freedom.
    """

    name: PrefixedName
    """
    The name of the degree of freedom.
    """

    limits: DegreeOfFreedomLimits
    """
    The invalid limits.
    """

    def error_message(self) -> str:
        return f"Lower limit for {self.name} must be less than upper limit. Given limits: {self.limits}."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class MissingPositionLimits(UsageError):
    """
    Raised when a target position must be derived from the limits of a degree of freedom
    that declares no position limits.
    """

    name: PrefixedName
    """
    The name of the degree of freedom.
    """

    limits: DegreeOfFreedomLimits
    """
    The limits without positions.
    """

    def error_message(self) -> str:
        return (
            f"Degree of freedom {self.name} must declare position limits. "
            f"Given limits: {self.limits}."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class MissingConnectionParentError(UsageError):
    """
    Raised when a connection is spawned without a parent kinematic structure entity.
    """

    connection_name: str | None
    """
    The name of the connection specification that was spawned without a parent.
    """

    def error_message(self) -> str:
        return (
            f"Connecting the connection '{self.connection_name}' requires a parent kinematic structure entity, "
            f"but None could be identified."
        )

    def suggest_correction(self) -> str:
        return (
            "pass the parent entity via the 'parent' keyword argument of connect, or make sure that the current "
            "world is not empty."
        )


@dataclass(kw_only=True)
class UnnormalizedScrewAxisError(UsageError):
    """
    Raised when the screw axis of a screw axis connection is not normalized: one that
    rotates must rotate one radian per unit of position, and one that does not rotate
    must translate one meter per unit of position.
    """

    screw_axis: ScrewAxis
    """
    The screw axis the connection was given.
    """

    def error_message(self) -> str:
        return (
            f"the screw axis (ω, v) = {self.screw_axis.to_np().tolist()} is not "
            f"normalized."
        )

    def suggest_correction(self) -> str:
        return (
            "give a rotating screw axis a unit rotation per unit of position, and one "
            "that only translates a unit translation; use the multiplier to scale the "
            "position."
        )


@dataclass(kw_only=True)
class ScrewAxisWithoutTranslationError(UsageError):
    """
    Raised when a translation is asked of a screw axis connection that only rotates its
    child, so that no position advances the child along the axis.
    """

    screw_axis: ScrewAxis
    """
    The screw axis of the connection.
    """

    def error_message(self) -> str:
        return (
            f"the screw axis (ω, v) = {self.screw_axis.to_np().tolist()} has no "
            f"translation, so the child never translates along it."
        )

    def suggest_correction(self) -> str:
        return "give the rotation as a position in radians instead."


@dataclass(kw_only=True)
class MissingURDFJointAxisError(UsageError):
    """
    Raised when a movable URDF joint declares no axis to move along.
    """

    joint_name: str
    """
    The name of the joint that declares no axis.
    """

    joint_type: str
    """
    The URDF type of the joint.
    """

    def error_message(self) -> str:
        return f"The {self.joint_type} URDF joint '{self.joint_name}' declares no axis."

    def suggest_correction(self) -> str:
        return (
            'declare the axis the joint moves along with an <axis xyz="..."/> element.'
        )


@dataclass(kw_only=True)
class ZeroLengthURDFJointAxisError(UsageError):
    """
    Raised when a URDF joint declares an axis of zero length, which names no direction.
    """

    joint_name: str
    """
    The name of the joint whose axis has zero length.
    """

    def error_message(self) -> str:
        return f"The URDF joint '{self.joint_name}' declares an axis of zero length."

    def suggest_correction(self) -> str:
        return "declare a non-zero axis for the joint."


@dataclass(kw_only=True)
class MimicDofLimitOverwriteError(UsageError):
    """
    Raised when trying to overwrite the limits of a mimic degree of freedom.
    """

    dof_name: PrefixedName
    """
    The name of the mimic degree of freedom.
    """

    def error_message(self) -> str:
        return (
            f"Cannot overwrite limits of the mimic DOF '{self.dof_name}'. "
            f"Mimic DOF limits are derived from the DOF they mimic."
        )

    def suggest_correction(self) -> str:
        return "use .raw_dof._overwrite_dof_limits instead."


@dataclass(kw_only=True)
class MismatchingWorld(UsageError):
    """
    Raised when two entities belong to different worlds.
    """

    expected_world: World
    """
    The expected world.
    """

    given_world: World
    """
    The given world.
    """

    def error_message(self) -> str:
        return (
            f"The two entities have mismatching worlds: expected world '{self.expected_world.name}', "
            f"given world '{self.given_world.name}'. Entities can only reference each other when they belong to "
            f"the same world."
        )

    def suggest_correction(self) -> str:
        return (
            "bring everything into one world first, e.g. with "
            "world.merge_world(other_world) or world.merge_world_at_pose(other_world, pose)."
        )


@dataclass(kw_only=True)
class UnknownSemanticRelationshipField(UsageError):
    """
    Raised when a field name is given that is not a field of the annotation for the kind
    of semantic relationship asked about.
    """

    annotation: type[SemanticAnnotation]
    """
    The annotation type whose field was asked for.
    """

    field_name: str
    """
    The field name that is not a field of the kind of relationship.
    """

    relationship_type: type[IsSemanticRelationship]
    """
    The kind of semantic relationship the field was asked for.
    """

    available_fields: list[str]
    """
    The names of the annotation's fields of that kind of relationship.
    """

    def error_message(self) -> str:
        return (
            f"{self.annotation.__name__} has no field '{self.field_name}' marked "
            f"{self.relationship_type.__name__}."
        )

    def suggest_correction(self) -> str:
        return (
            f"The fields marked {self.relationship_type.__name__} are: "
            f"{', '.join(self.available_fields) or '(none)'}."
        )


@dataclass(kw_only=True)
class NoFieldAcceptsEntity(UsageError):
    """
    Raised when an entity is to be related to an annotation, but no field of the
    annotation for that kind of semantic relationship accepts its type.
    """

    annotation: SemanticAnnotation
    """
    The annotation the entity was to be related to.
    """

    entity: Any
    """
    The entity no field accepts.
    """

    relationship_type: type[IsSemanticRelationship]
    """
    The kind of semantic relationship the entity was to be related by.
    """

    def error_message(self) -> str:
        return (
            f"{type(self.entity).__name__} cannot be related to "
            f"{type(self.annotation).__name__}: none of its fields marked "
            f"{self.relationship_type.__name__} accepts it."
        )

    def suggest_correction(self) -> str:
        return (
            f"Check the mixins of {type(self.annotation).__name__} for its fields marked "
            f"{self.relationship_type.__name__}, and add a mixin for "
            f"{type(self.entity).__name__} where it belongs."
        )


@dataclass(kw_only=True)
class SeveralFieldsAcceptEntity(UsageError):
    """
    Raised when an entity is to be related to an annotation, but several fields of the
    annotation for that kind of semantic relationship accept its type.
    """

    annotation: SemanticAnnotation
    """
    The annotation the entity was to be related to.
    """

    entity: Any
    """
    The entity several fields accept.
    """

    relationship_type: type[IsSemanticRelationship]
    """
    The kind of semantic relationship the entity was to be related by.
    """

    field_names: list[str]
    """
    The names of the fields that accept the entity.
    """

    def error_message(self) -> str:
        return (
            f"{type(self.entity).__name__} cannot be related to "
            f"{type(self.annotation).__name__} unambiguously: its fields "
            f"{', '.join(self.field_names)}, marked {self.relationship_type.__name__}, "
            f"all accept it."
        )

    def suggest_correction(self) -> str:
        return f"Pass field_name to choose one of {', '.join(self.field_names)}."


@dataclass(kw_only=True)
class CollisionDiffersFromVisualError(UsageError):
    """
    Raised when a part is split off a body whose collision shapes are not its visual
    shapes, such as a convex decomposition, which cutting the visual shapes would throw
    away.
    """

    body_name: PrefixedName
    """
    The name of the body.
    """

    def error_message(self) -> str:
        return (
            f"The collision shapes of '{self.body_name}' differ from its visual shapes, "
            f"so splitting a part off would replace them by pieces of the visual shapes."
        )

    def suggest_correction(self) -> str:
        return (
            "split the parts off before decomposing the collision shapes, or give the "
            "PartSplitter a decomposer that decomposes each piece again."
        )


@dataclass(kw_only=True)
class NoSinglePartWholeRelationshipField(UsageError):
    """
    Raised when the part-whole relationship field a part goes to is chosen by the part's
    type alone, but not exactly one field of the annotation holds parts of that type.
    """

    annotation: type[HasRootBody]
    """
    The annotation type the part is for.
    """

    part_type: type[HasRootBody]
    """
    The type of the part.
    """

    matching_fields: list[str]
    """
    The names of the annotation's part-whole relationship fields that hold parts of that
    type.
    """

    def error_message(self) -> str:
        return (
            f"{self.annotation.__name__} has {len(self.matching_fields)} part-whole "
            f"relationship fields for a {self.part_type.__name__}: "
            f"{', '.join(self.matching_fields) or '(none)'}."
        )

    def suggest_correction(self) -> str:
        return "name the field the part goes to."


@dataclass(kw_only=True)
class PartWholeCardinalityError(UsageError):
    """
    Raised when a part specification supplies a list of parts for a singular (non-to-
    many) part-whole relationship field.
    """

    annotation_type_name: str
    """
    The name of the annotation type the parts were being mounted onto.
    """

    field_name: str
    """
    The singular part-whole relationship field that was given a list of parts.
    """

    def error_message(self) -> str:
        return (
            f"The part-whole relationship field '{self.field_name}' of "
            f"'{self.annotation_type_name}' is singular and accepts only one part, "
            f"but a list of parts was supplied."
        )

    def suggest_correction(self) -> str:
        return "supply a single part specification for this field instead of a list."


@dataclass(kw_only=True)
class PartWholeFieldInAnnotationKwargs(UsageError):
    """
    Raised when ``annotation_kwargs`` contains a key that names a part-whole
    relationship field.

    Such fields must be supplied via ``part_specifications`` on the annotation
    specification factory so they are spawned and mounted, not passed straight to the
    annotation constructor.
    """

    annotation_type_name: str
    """
    The name of the annotation type the keyword arguments were meant for.
    """

    field_names: list[str]
    """
    The offending ``annotation_kwargs`` keys that name part-whole relationship fields.
    """

    def error_message(self) -> str:
        return (
            f"annotation_kwargs for '{self.annotation_type_name}' contains part-whole relationship "
            f"fields: {', '.join(self.field_names)}."
        )

    def suggest_correction(self) -> str:
        return "move these entries to part_specifications instead of annotation_kwargs."


@dataclass(kw_only=True)
class MechanicalJointAlreadyMounted(UsageError):
    """
    Raised when a mechanical joint that already connects a child is mounted onto a
    different whole.

    If you think a single Mechanical Joint should be able to have multiple children,
    contact @LucaKro.
    """

    joint: SemanticAnnotation
    """
    The mechanical joint being mounted.
    """

    main_has_root_body_annotation: SemanticAnnotation
    """
    The annotation (the whole) the joint was being mounted onto.
    """

    def error_message(self) -> str:
        return (
            f"{type(self.joint).__name__} already connects a child and cannot be mounted onto "
            f"{type(self.main_has_root_body_annotation).__name__}: a mechanical joint connects exactly one child."
        )

    def suggest_correction(self) -> str:
        return "if you think that you found a case where this error does not apply, please contact @LucaKro"


@dataclass(kw_only=True)
class SemanticAnnotationCircularDependencyError(UsageError):
    """
    Raised when a circular dependency between semantic annotations is detected.
    """

    semantic_annotations: list[SemanticAnnotation]
    """
    The list of semantic annotations that in which a circular dependency is detected.
    """

    def error_message(self) -> str:
        return f"The following semantic annotations have circular dependencies: {self.semantic_annotations}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class MissingMovableJointError(UsageError):
    """
    Raised when a part is to be moved, but nothing moves it: its root is fixed to its
    parent.
    """

    semantic_annotation: SemanticAnnotation
    """
    The part that has no movable joint.
    """

    def error_message(self) -> str:
        return (
            f"{type(self.semantic_annotation).__name__} {self.semantic_annotation.name} "
            f"has no movable joint: its root is fixed to its parent."
        )

    def suggest_correction(self) -> str:
        return (
            "create it with an active parent_connection_specification, or mount it on "
            "one with mount_on_movable_joint."
        )


@dataclass(kw_only=True)
class MissingSemanticAnnotationError(UsageError):
    """
    Raised when a semantic annotation is required but missing.
    """

    semantic_annotation_class: type[SemanticAnnotation]
    """
    The semantic annotation class that requires another semantic annotation.
    """

    missing_semantic_annotation_class: type[SemanticAnnotation]
    """
    The missing semantic annotation class.
    """

    def error_message(self) -> str:
        return (
            f"The semantic annotation of type {self.missing_semantic_annotation_class.__name__} is required"
            f" by {self.semantic_annotation_class.__name__}, but is missing."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class InvalidPlaneDimensions(UsageError):
    """
    Raised when the depth of a plane is not less than its width or height.
    """

    scale: Scale
    """
    The scale of the plane.
    """

    clazz: type
    """
    The class for which the dimensions are invalid.
    """

    def error_message(self) -> str:
        return f"The Dimensions {self.scale} are invalid for the class {self.clazz.__name__}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class HandleWiderThanLong(UsageError):
    """
    Raised when a handle scale is wider (y) than it is long (z).
    """

    scale: Scale
    """
    The scale the handle geometry was requested with.
    """

    def error_message(self) -> str:
        return (
            f"The handle scale {self.scale} is wider (y={self.scale.y}) than it is "
            f"long (z={self.scale.z})."
        )

    def suggest_correction(self) -> str:
        return (
            "pass the length of the handle as z and its width as y, and roll the "
            "handle pose to lay the bar along the front it is mounted on."
        )


@dataclass(kw_only=True)
class UselessConceptError(UsageError):
    """
    Used to indicate that the operation the user is trying to perform is not useful in
    the current context, even though it might be technically possible.
    """

    reason: str
    """
    Why the operation is not useful in this context.
    """

    def error_message(self) -> str:
        return self.reason

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class InvalidHingeActiveAxis(UsageError):
    """
    Raised when an invalid axis is provided.
    """

    axis: Vector3Dimensional
    """
    The invalid axis.
    """

    def error_message(self) -> str:
        return f"Axis {self.axis} provided when trying to calculate the hinge position is invalid."

    def suggest_correction(self) -> str:
        return "if you think this is incorrect, consider extending Door.calculate_self_T_movable_joint."


@dataclass(kw_only=True)
class SemanticAnnotationNotInWorldError(UsageError):
    """
    Raised when an operation needs the world of a semantic annotation that belongs to
    none.
    """

    semantic_annotation: SemanticAnnotation

    def error_message(self) -> str:
        return (
            f"Semantic annotation {self.semantic_annotation} does not belong to a world, "
            f"but this operation requires one."
        )

    def suggest_correction(self) -> str:
        return "add it first via world.add_semantic_annotation(annotation)."


@dataclass(kw_only=True)
class MissingWorldModificationContextError(UsageError):
    """
    Raised when a method that modifies the world model is called outside a world
    modification context.
    """

    function: Callable

    def _public_function_name(self) -> str:
        # Strip leading underscores so the hint shows the public method, not the internal one it delegates to.
        return getattr(self.function, "__name__", repr(self.function)).lstrip("_")

    def error_message(self) -> str:
        return (
            f"'{self._public_function_name()}' modifies the world model and must be called inside "
            f"a world modification context."
        )

    def suggest_correction(self) -> str:
        function_name = self._public_function_name()
        return (
            f"wrap the call like this:\n"
            f"    with world.modify_world():\n"
            f"        world.{function_name}(...)"
        )


@dataclass(kw_only=True)
class MismatchingPublishChangesAttribute(UsageError):
    """
    Raised when trying to enter a nested world modification or state batch context with
    a different publish_changes policy than the context it is nested in.
    """

    active_publish_changes: bool
    """
    The publish_changes of the currently active context.
    """

    proposed_publish_changes: bool
    """
    The publish_changes of the context that is being entered.
    """

    def error_message(self) -> str:
        return (
            f"Cannot enter context with publish_changes={self.proposed_publish_changes} when the currently active "
            f"modification context has publish_changes={self.active_publish_changes}."
        )

    def suggest_correction(self) -> str:
        return "make sure to not nest contexts with different publish_changes states."


@dataclass(kw_only=True)
class MissingPublishChangesKWARG(UsageError):
    """
    Raised when a synchronizer is notified without ``publish_changes`` passed as a
    keyword argument.
    """

    kwargs: dict[str, Any]

    def error_message(self) -> str:
        return (
            f"publish_changes must be provided as a keyword argument, but got {self.kwargs}. "
            f"If you see this exception you probably notified a synchronizer without setting publish_changes, "
            f"which will cause hard to debug issues."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class StateUpdateContainsUnknownDegreesOfFreedomError(UsageError):
    """
    Raised when a WorldStateUpdate is received that contains one or more DOF identifiers
    absent from the world state index.

    This indicates a severe model/state desynchronization that must be investigated
    rather than silently ignored.
    """

    unknown_identifiers: list[UUID]
    """
    List of unknown DOF UUIDs that were attempted to update the state of.
    """

    def error_message(self) -> str:
        return (
            f"Received a WorldStateUpdate containing {len(self.unknown_identifiers)} "
            f"DOF identifier(s) absent from the world state index: "
            f"{self.unknown_identifiers}. "
            "This means the world model and state are severely out of sync."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class StateUpdateContainsNonNumericValuesError(UsageError):
    """
    Raised when a received WorldStateUpdate gives a degree of freedom a value that is
    not a number.
    """

    non_numeric_states: list[Any]
    """
    The values that are not numbers.
    """

    def error_message(self) -> str:
        return (
            f"Received a WorldStateUpdate whose states {self.non_numeric_states} are "
            f"not numbers."
        )

    def suggest_correction(self) -> str:
        return "publish the positions of degrees of freedom as numbers."


@dataclass(kw_only=True)
class WorldHasNoSynchronizerError(UsageError):
    """
    Raised when the synchronizer of a world is asked for, but the world publishes its
    changes nowhere.
    """

    world: World
    """
    The world without a synchronizer.
    """

    def error_message(self) -> str:
        return f"{self.world} does not publish its changes to other processes."

    def suggest_correction(self) -> str:
        return "Create a WorldSynchronizer for this world."


@dataclass(kw_only=True)
class WorldHasMultipleSynchronizersError(UsageError):
    """
    Raised when the synchronizer of a world is asked for, but several of them publish
    its changes, leaving it undecided which stream a position would refer to.
    """

    world: World
    """
    The world with more than one synchronizer.
    """

    synchronizer_count: int
    """
    How many synchronizers publish the changes of the world.
    """

    def error_message(self) -> str:
        return (
            f"{self.synchronizer_count} synchronizers publish the changes of "
            f"{self.world}."
        )

    def suggest_correction(self) -> str:
        return "Close all but one of them."


@dataclass(kw_only=True)
class WorldHasMultipleTfPublishersError(UsageError):
    """
    Raised when the tf publisher of a world is asked for, but several of them publish
    its tf tree, leaving it undecided which one names its frames.
    """

    world: World
    """
    The world with more than one tf publisher.
    """

    publisher_count: int
    """
    How many publishers publish the tf tree of the world.
    """

    def error_message(self) -> str:
        return f"{self.publisher_count} publishers publish the tf tree of {self.world}."

    def suggest_correction(self) -> str:
        return "Stop all but one of them."


@dataclass(kw_only=True)
class ApplyMissedMessagesWhileWorldIsBeingModifiedError(UsageError):
    """
    Raised when apply_missed_messages is called while a modify_world context is active
    on the synchronizer's world.

    Applying missed messages requires entering a modify_world context internally, which
    would conflict with any currently active modify_world context due to mismatching
    publish_changes policies.
    """

    def error_message(self) -> str:
        return "apply_missed_messages must not be called while a modify_world context is active on the synchronizer's world."

    def suggest_correction(self) -> str:
        return "call apply_missed_messages after the modify_world context has exited."


@dataclass(kw_only=True)
class DuplicateWorldEntityError(UsageError):
    """
    Raised when a lookup that must find one world entity finds several.
    """

    world_entities: list[WorldEntity]

    def error_message(self) -> str:
        names = [str(world_entity.name) for world_entity in self.world_entities]
        return f"Multiple world entities match: {names}, but the result must be unique."

    def suggest_correction(self) -> str:
        return (
            "if this came from a lookup with a plain string name, disambiguate by passing a "
            "PrefixedName with the desired prefix, or use the plural get_..._by_name variant "
            "to retrieve all matches."
        )


@dataclass(kw_only=True)
class DuplicateRobotAssignmentsError(UsageError):
    """
    Raised when a robot part is assigned to multiple robots, which should not happen.
    """

    robot_part: AbstractRobotPart
    """
    The robot part that is assigned to multiple robots.
    """

    robots: list[AbstractRobot]
    """
    The robots that are already assigned to the robot part.
    """

    def error_message(self) -> str:
        return (
            f"Robot part {self.robot_part} is assigned to multiple robots: {self.robots}."
            f" Each robot part should be assigned to at most one robot."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class ParsingError(DataclassException, Exception):
    """
    An error that happens during parsing of files.
    """

    file_path: str | None = None

    def error_message(self) -> str:
        return f"Error parsing file {self.file_path}."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class PackageResolutionError(ParsingError):
    """
    Raised when a ROS package name cannot be resolved to a directory.
    """

    package_name: str = field(kw_only=True)
    """
    The package name that could not be resolved.
    """

    details: str | None = field(kw_only=True, default=None)
    """
    Details about why the resolution failed.
    """

    def error_message(self) -> str:
        message = f"Could not resolve package '{self.package_name}'."
        if self.details:
            message += f" Details: {self.details}"
        return message

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class PathResolutionError(ParsingError):
    """
    Raised when a URI cannot be resolved to a local file path.
    """

    uri: str = field(kw_only=True)
    """
    The URI that could not be resolved.
    """

    details: str | None = field(kw_only=True, default=None)
    """
    Details about why the resolution failed.
    """

    def error_message(self) -> str:
        message = f"Could not resolve path '{self.uri}'."
        if self.details:
            message += f" Details: {self.details}"
        return message

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class DatasetServerError(ParsingError):
    """
    Raised when a dataset server does not answer with what was asked of it.
    """

    url: str = field(kw_only=True)
    """
    The address that was requested.
    """

    status_code: int = field(kw_only=True)
    """
    The status the server answered with.
    """

    def error_message(self) -> str:
        return f"The dataset server answered {self.status_code} for '{self.url}'."

    def suggest_correction(self) -> str:
        if self.status_code == HTTPStatus.NOT_FOUND:
            return (
                "check that the dataset server serves the directory this path is under."
            )
        return (
            "check that the dataset server is reachable and serving the dataset root."
        )


@dataclass(kw_only=True)
class WorldEntityNotFoundError(UsageError):
    """
    Raised when no world entity has the name or hash looked up.
    """

    name_or_hash: str | PrefixedName | int

    suggestions: list[str | PrefixedName] = field(default_factory=list)
    """
    Names of existing world entities that closely match the searched name.
    """

    def error_message(self) -> str:
        if isinstance(self.name_or_hash, (str, PrefixedName)):
            return f"No world entity with name '{self.name_or_hash}' found."
        return f"No world entity with hash {self.name_or_hash} found."

    def suggest_correction(self) -> str:
        if not self.suggestions:
            return ""
        formatted_suggestions = ", ".join(
            f"'{suggestion}'" for suggestion in self.suggestions
        )
        return f"did you mean: {formatted_suggestions}?"


@dataclass(kw_only=True)
class MissingDefaultCameraError(UsageError):
    """
    Raised when trying to access the default camera of a robot that does not have a
    default camera.
    """

    robot: type[AbstractRobot]
    """
    The robot that does not have a default camera.
    """

    def error_message(self) -> str:
        return f"Robot {self.robot.name} does not have a default camera."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NoLaserScanReceived(UsageError):
    """
    Raised when reading a lidar that has not received a scan yet.
    """

    topic_name: str
    """
    The topic the lidar is waiting for a scan on.
    """

    def error_message(self) -> str:
        return f"No laser scan has been received on '{self.topic_name}' yet."

    def suggest_correction(self) -> str:
        return f"check that something publishes on '{self.topic_name}' and that the node has been spun since."


@dataclass(kw_only=True)
class InputAlreadyAddedError(UsageError):
    """
    Raised when an input is added to a loop that already applies it.
    """

    synchronizer: InputSynchronizer
    """
    The input that was added a second time.
    """

    def error_message(self) -> str:
        return f"The loop already applies {self.synchronizer}."

    def suggest_correction(self) -> str:
        return "add every input only once per loop."


@dataclass(kw_only=True)
class AlreadyTrackedByTfFrameError(UsageError):
    """
    Raised when a connection is registered for tf tracking a second time.
    """

    connection_name: str
    """
    The name of the connection that is already tracked.
    """

    tf_parent_frame: str
    """
    The tf parent frame the connection is already tracked with.
    """

    tf_child_frame: str
    """
    The tf child frame the connection is already tracked with.
    """

    def error_message(self) -> str:
        return (
            f"Connection '{self.connection_name}' is already tracked with a tf frame: "
            f"'{self.tf_parent_frame}'<-'{self.tf_child_frame}'"
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class UnboundMessageTypeError(UsageError):
    """
    Raised when a topic subscriber does not name the type of its messages.
    """

    subscriber_type: type
    """
    The subscriber whose message type is unknown.
    """

    def error_message(self) -> str:
        return (
            f"'{self.subscriber_type.__name__}' does not name the type of the "
            f"messages it reads."
        )

    def suggest_correction(self) -> str:
        return (
            f"Declare it in the bases of '{self.subscriber_type.__name__}', as in "
            f"'LatestMessageSubscriber[Odometry]'."
        )


@dataclass(kw_only=True)
class ConnectionCannotBeTrackedByTfFrameError(UsageError):
    """
    Raised when a connection without 6 degrees of freedom is registered for tf tracking.
    """

    connection: Connection
    """
    The connection that cannot be tracked.
    """

    def error_message(self) -> str:
        return (
            f"Can only sync Connection6DoF with tf, but '{str(self.connection.name)}' is of "
            f"type '{type(self.connection).__name__}'."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class InvalidBeamCount(UsageError):
    """
    Raised when deriving a scan pattern from a beam count too small to space beams by.
    """

    beam_count: int
    """
    The beam count that was rejected.
    """

    def error_message(self) -> str:
        return f"A scan pattern cannot be derived from {self.beam_count} beams."

    def suggest_correction(self) -> str:
        return "give at least two beams, or state the angle increment directly."


@dataclass(kw_only=True)
class InvalidScanPattern(UsageError):
    """
    Raised when a scan pattern describes a sweep a scanner cannot perform.
    """

    pattern: ScanPattern
    """
    The pattern that was rejected.
    """

    reason: str
    """
    What about the pattern is wrong.
    """

    def error_message(self) -> str:
        return f"Invalid scan pattern {self.pattern}: {self.reason}."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class MissingWorldError(UsageError):
    """
    Raised when trying to access a world that is None, but a world is required for the
    operation.
    """

    def error_message(self) -> str:
        return "A world is required for this operation, but None was found."

    def suggest_correction(self) -> str:
        return "make sure the involved entities have been added to a world before calling this."


@dataclass(kw_only=True)
class WorldEntityWithIDNotFoundError(WorldEntityNotFoundError):
    """
    Raised when no world entity has the id looked up.
    """

    name_or_hash: UUID = None

    def error_message(self) -> str:
        return f"WorldEntity with id {self.name_or_hash} not found"

    def suggest_correction(self) -> str:
        return ""

    @property
    def id(self) -> UUID:
        return self.name_or_hash


@dataclass(kw_only=True)
class AlreadyBelongsToAWorldError(UsageError):
    """
    Raised when an entity that belongs to one world is added to another.
    """

    world: World
    type_trying_to_add: type[WorldEntity]

    def error_message(self) -> str:
        return (
            f"Cannot add this {self.type_trying_to_add.__name__} because it already belongs to the world "
            f"'{self.world.name}'. A world entity can belong to at most one world."
        )

    def suggest_correction(self) -> str:
        return "to combine two worlds, use world.merge_world(other_world); to reuse an entity, create a fresh copy."


@dataclass(kw_only=True)
class DoesNotBelongToAWorldError(UsageError):
    """
    Raised when trying to use a world entity that does not belong to any world in a
    context where it must belong to a world.
    """

    world_entity: WorldEntity
    """
    The world entity that does not belong to a world.
    """

    def error_message(self) -> str:
        return f"WorldEntity '{self.world_entity.name}' does not belong to a world, but this operation requires one."

    def suggest_correction(self) -> str:
        return (
            "add it to a world first, e.g.:\n"
            "    with world.modify_world():\n"
            "        world.add_kinematic_structure_entity(entity)"
        )


@dataclass(kw_only=True)
class WorldEntityWithIDNotInKwargs(UntrackedObjectError):
    """
    Raised when a JSON document refers to a world entity that was neither deserialized
    from it nor is part of the world it is deserialized into.
    """

    key: UUID
    """
    The id of the world entity the document refers to.
    """

    world_entity_name: PrefixedName | None = None
    """
    The name the reference to that entity went by when it was written.

    Says which entity is meant where the id alone says nothing. ``None``
    where the reference carries no name, and never used to look an
    entity up: the id is its identity.
    """

    def error_message(self) -> str:
        named_entity = (
            f"World entity '{self.world_entity_name}' ({self.key})"
            if self.world_entity_name is not None
            else f"World entity '{self.key}'"
        )
        return f"{named_entity} is not in the kwargs of the method that created it."

    def suggest_correction(self) -> str:
        return ""


class AmbiguousNameError(ValueError):
    """
    Raised when more than one semantic annotation class matches a given name with the
    same score.
    """


class UnresolvedNameError(ValueError):
    """
    Raised when no semantic annotation class matches a given name.
    """


@dataclass(kw_only=True)
class RootNodeNotFoundError(DataclassException):
    """
    Raised when the root node cannot be found or is ambiguous in a scene graph.
    """

    candidates: list[str]
    """
    The candidate node names that were considered as potential roots.
    """

    def error_message(self) -> str:
        return f"Could not determine unique root node. Candidates: {self.candidates}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class CollisionCheckingError(DataclassException):
    """
    Base class for errors during collision checking.
    """


@dataclass(kw_only=True)
class InvalidCollisionCheckError(CollisionCheckingError):
    """
    Base of the errors raised for a collision check that cannot be performed.
    """

    collision_check: CollisionCheck


@dataclass(kw_only=True)
class NegativeCollisionCheckingDistanceError(InvalidCollisionCheckError):
    """
    Raised when a collision check has a negative distance.
    """

    def error_message(self) -> str:
        return f"Distance must be positive, got {self.collision_check.distance}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class InvalidBodiesInCollisionCheckError(InvalidCollisionCheckError):
    """
    Raised when a collision check is between a body and itself.
    """

    def error_message(self) -> str:
        return f"Body_a and body_b must be different, got {self.collision_check.body_a} and {self.collision_check.body_b}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class BodyHasNoGeometryError(InvalidCollisionCheckError):
    """
    Raised when a body of a collision check has no collision shapes.
    """

    def error_message(self) -> str:
        bodies_without_geometry = [
            body
            for body in (self.collision_check.body_a, self.collision_check.body_b)
            if not body.has_collision()
        ]
        return " ".join(
            f"Body {body.name} has no collision geometry."
            for body in bodies_without_geometry
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class TemporaryCollisionRulesDependOnOrder(CollisionCheckingError):
    """
    Raised when temporary collision rules are put in force next to others, and which
    body pairs are checked at which distance would depend on which of them came first.
    """

    rules_in_force: list[CollisionRule]
    """
    The temporary rules that were in force already.
    """

    added_rules: list[CollisionRule]
    """
    The temporary rules that were to be put in force next to them.
    """

    def error_message(self) -> str:
        return (
            f"The temporary collision rules {self.added_rules} and the ones already "
            f"in force, {self.rules_in_force}, decide differently about the same "
            f"body pairs, so the outcome would depend on which were added first."
        )

    def suggest_correction(self) -> str:
        return (
            "Put rules that overrule each other in force together, in the order "
            "they are meant to apply, or do not let them be in force at once."
        )


@dataclass(kw_only=True)
class AtomicWorldModificationNotAtomic(DataclassException):
    """
    Exception raised when atomic world modifications are overlapping.

    If this exception is raised, it means that somewhere in the code a function
    decorated with @atomic_world_modification triggered another function decorated with
    it. This must not happen ever!
    """

    modification: Callable
    """
    The callable that tried to atomically modify the world.
    """

    world: World
    """
    The world where this happened.
    """

    def error_message(self) -> str:
        return (
            f"World '{self.world.name}' is already being modified atomically by "
            f"'{self.world._current_active_atomic_world_modification.__name__}' while "
            f"'{self.modification.__name__}' attempted another atomic world modification. "
            f"Atomic world modifications must never trigger each other."
        )

    def suggest_correction(self) -> str:
        return (
            "this is an internal error in semantic_digital_twin, not a usage error - "
            "please open a bug report with the stack trace."
        )


@dataclass(kw_only=True)
class PointOccupiedError(DataclassException):
    """
    Error that is raised when a pose is occupied or not in the search space of a
    Connectivity Graphs.
    """

    point: Point
    """
    The point that is occupied.
    """

    def error_message(self) -> str:
        return f"The point {self.point} is occupied."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class MultiSimError(DataclassException):
    """
    Base class for all MultiSim-related exceptions.
    """


@dataclass(kw_only=True)
class QuaternionConversionError(MultiSimError):
    """
    Raised when a rotation matrix cannot be converted to a quaternion.
    """

    rotation_matrix: Any
    """
    The rotation matrix that could not be converted.
    """

    reason: str
    """
    The error message of the underlying conversion failure.
    """

    def error_message(self) -> str:
        return (
            f"Error converting rotation matrix to quaternion. "
            f"Rotation matrix:\n{self.rotation_matrix}\nError message: {self.reason}"
        )

    def suggest_correction(self) -> str:
        return ""


class MujocoError(MultiSimError):
    """
    Base class for all MuJoCo-related exceptions.
    """


class MujocoEntityNotFoundError(MujocoError):
    """
    Raised when a MuJoCo entity of a given type and name cannot be found.
    """

    entity_name: str
    entity_type: mujoco.mjtObj
    action: str = "find"

    def error_message(self) -> str:
        return f"Failed to {self.action}: type={self.entity_type}, name='{self.entity_name}'"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class VideoRecordingError(MultiSimError):
    """
    Base class for all
    :class:`~semantic_digital_twin.adapters.mujoco_video_recording.MujocoVideoRecorder`
    exceptions.
    """


@dataclass(kw_only=True)
class VideoRecordingAlreadyStartedError(VideoRecordingError):
    """
    Raised when
    :meth:`~semantic_digital_twin.adapters.mujoco_video_recording.MujocoVide
    oRecorder.start`
    is called on a recorder that is already recording.
    """

    world: World
    """
    The world the recorder is already recording.
    """

    def error_message(self) -> str:
        return f"Video recording for {self.world} was already started."

    def suggest_correction(self) -> str:
        return "call stop() before starting a new recording."


@dataclass(kw_only=True)
class VideoRecordingNotStartedError(VideoRecordingError):
    """
    Raised when
    :meth:`~semantic_digital_twin.adapters.mujoco_video_recording.MujocoVide
    oRecorder.stop`
    is called on a recorder that was never started.
    """

    world: World
    """
    The world the recorder was supposed to be recording.
    """

    def error_message(self) -> str:
        return f"Video recording for {self.world} was never started."

    def suggest_correction(self) -> str:
        return "call start() before stop()."


@dataclass(kw_only=True)
class EmptyWorldVideoRecordingError(VideoRecordingError):
    """
    Raised when a default overview camera cannot be computed because the world has no
    geometry to frame.
    """

    world: World
    """
    The world that has no geometry.
    """

    def error_message(self) -> str:
        return (
            f"Cannot compute an overview camera for {self.world}: it has no geometry."
        )

    def suggest_correction(self) -> str:
        return "add at least one body with geometry to the world, or pass an explicit camera."


@dataclass(kw_only=True)
class EmptyVideoRecordingError(VideoRecordingError):
    """
    Raised when
    :meth:`~semantic_digital_twin.adapters.mujoco_video_recording.RecordedVideo.write`
    is called on a recording that has no frames.
    """

    output_path: Path
    """
    The path the (empty) video was supposed to be written to.
    """

    def error_message(self) -> str:
        return f"Cannot write a video to {self.output_path}: no frames were captured."

    def suggest_correction(self) -> str:
        return "call start() and let the recorder run for at least one frame period before stop()."


@dataclass(kw_only=True)
class InvalidVideoRecordingRateError(VideoRecordingError):
    """
    Raised when a
    :class:`~semantic_digital_twin.adapters.mujoco_video_recording.MujocoVideoRecorder`
    is configured with a non-positive rate.
    """

    field_name: str
    """
    The name of the misconfigured field.
    """

    value: int
    """
    The non-positive value that was given.
    """

    def error_message(self) -> str:
        return f"{self.field_name} must be positive, got {self.value}."

    def suggest_correction(self) -> str:
        return "use a positive integer."


@dataclass(kw_only=True)
class MergedRobotAnnotationNotFound(UsageError):
    """
    Raised when merging a robot into a world produced no semantic annotation for the
    branch the robot was annotated on.
    """

    annotation_type_name: str
    """
    The name of the robot annotation type that was expected in the merged world.
    """

    annotation_root_id: UUID
    """
    The identifier of the annotated robot's root entity.
    """

    def error_message(self) -> str:
        return (
            f"The merged world holds no '{self.annotation_type_name}' annotation rooted "
            f"at the entity '{self.annotation_root_id}'."
        )

    def suggest_correction(self) -> str:
        return (
            "check that merging the robot world replays its semantic annotations into "
            "the target world."
        )


@dataclass(kw_only=True)
class ConnectionsOutsideEndEffector(UsageError):
    """
    Raised when a gripper specification's joint state moves connections that do not
    belong to the specification's end effector.
    """

    end_effector: EndEffector
    """
    The end effector the specification was built for.
    """

    foreign_connection_names: list[str]
    """
    The names of the connections in the joint state that are not active connections of
    the end effector.
    """

    def error_message(self) -> str:
        return (
            f"The joint state moves connections that do not belong to the end effector "
            f"'{self.end_effector.name}': {self.foreign_connection_names}."
        )

    def suggest_correction(self) -> str:
        return (
            "build the specification from a joint state whose connections are all "
            "active connections of the same end effector."
        )


@dataclass(kw_only=True)
class ExerciseVerificationFailed(UsageError):
    """
    Raised when a solution written in a self-assessment exercise does not satisfy one of
    the exercise's requirements.
    """

    requirement: str
    """
    The requirement that the solution failed to satisfy.
    """

    def error_message(self) -> str:
        return f"Your solution does not satisfy this requirement: {self.requirement}"

    def suggest_correction(self) -> str:
        return "revisit the task description of this exercise and adjust your solution."


@dataclass(kw_only=True)
class NothingHeld(UsageError):
    """
    Raised when the grasp of a gripper that holds nothing is asked for.
    """

    end_effector: EndEffector
    """
    The end effector that holds nothing.
    """

    def error_message(self) -> str:
        return f"The end effector '{self.end_effector.name}' holds no body."

    def suggest_correction(self) -> str:
        return (
            "check that a body is attached below the end effector's tool frame before "
            "reading the grasp it is held by."
        )


@dataclass(kw_only=True)
class NoGraspGeometry(UsageError):
    """
    Raised when an object's grasps are derived from its shape, but its root body has no
    shape to derive them from.
    """

    graspable: IsGraspable
    """
    The annotation whose grasps were asked for.
    """

    def error_message(self) -> str:
        return (
            f"The grasps of '{self.graspable.name}' follow its shape, but its root body "
            f"'{self.graspable.root.name}' offers none to follow."
        )

    def suggest_correction(self) -> str:
        return (
            "give the root body collision geometry, or annotate the object with a type "
            "whose grasps do not depend on its shape."
        )


@dataclass(kw_only=True)
class GraspNotOnObjectError(UsageError):
    """
    Raised when a grasp names a place that does not reach the surface of the object.
    """

    grasp: ObjectRelativeGrasp
    """
    The grasp that missed.
    """

    graspable: IsGraspable
    """
    The object it was meant for.
    """

    def error_message(self) -> str:
        return f"{self.grasp} does not reach the surface of '{self.graspable.name}'."

    def suggest_correction(self) -> str:
        return (
            "keep the parameters of the grasp within the bounds its strategy states, and "
            "check with reaches_surface_of before asking for its grasp candidate."
        )


@dataclass(kw_only=True)
class GripperAxesNotPerpendicular(UsageError):
    """
    Raised when a gripper's closing axis is not perpendicular to its approach axis, so
    the two cannot span a grasp frame.
    """

    end_effector: EndEffector
    """
    The end effector stating the axes.
    """

    def error_message(self) -> str:
        return (
            f"The end effector '{self.end_effector.name}' has an approach axis "
            f"{self.end_effector.approach_axis.to_np()[:3].tolist()} and a closing axis "
            f"{self.end_effector.closing_axis.to_np()[:3].tolist()} that are not "
            f"perpendicular."
        )

    def suggest_correction(self) -> str:
        return (
            "return a closing axis at a right angle to the approach axis, both in the "
            "tool frame."
        )


@dataclass(kw_only=True)
class MoreThanOneBodyHeld(UsageError):
    """
    Raised when a gripper's tool frame has more than one body attached to it.
    """

    end_effector: EndEffector
    """
    The end effector whose tool frame carries them.
    """

    held_bodies: list[KinematicStructureEntity]
    """
    The entities attached to that tool frame.
    """

    def error_message(self) -> str:
        names = [str(body.name) for body in self.held_bodies]
        return (
            f"The end effector '{self.end_effector.name}' has more than one body "
            f"attached to its tool frame: {names}."
        )

    def suggest_correction(self) -> str:
        return (
            "detach everything but the grasped body from the tool frame, so that the "
            "body the gripper holds is unambiguous."
        )


@dataclass(kw_only=True)
class NoSupportingSurfaceError(UsageError):
    """
    Raised when an annotation's geometry offers no surface anything could be supported
    on.
    """

    annotation: HasSupportingSurface
    """
    The annotation that was asked for its supporting surface.
    """

    def error_message(self) -> str:
        return (
            f"'{self.annotation.root.name}' has no supporting surface and none could "
            f"be derived from its geometry."
        )

    def suggest_correction(self) -> str:
        return (
            "attach a supporting surface region to the annotation, or give its root "
            "body geometry with an upward facing face."
        )


@dataclass(kw_only=True)
class DuplicateSimulatorPropertyError(UsageError):
    """
    Raised when an entity carries more than one simulator property of a type of which a
    simulator reads exactly one.
    """

    property_type: type
    """
    The type of property attached more than once.
    """

    def error_message(self) -> str:
        return (
            f"The entity already carries a {self.property_type.__name__} simulator "
            "property."
        )

    def suggest_correction(self) -> str:
        return (
            "Modify the existing property in place instead of attaching a second one; "
            "HasSimulatorProperties.get_simulator_property_of_type returns it."
        )


@dataclass(kw_only=True)
class SimulationNotStartedError(UsageError):
    """
    Raised when a simulation is advanced before it was started.
    """

    world_name: str
    """
    Name of the root of the world whose simulation was advanced too early.
    """

    def error_message(self) -> str:
        return (
            f"The simulation of the world rooted at {self.world_name} has to be started "
            "before it can be advanced."
        )

    def suggest_correction(self) -> str:
        return "Call start() first, or drive the simulation inside a with block."


@dataclass(kw_only=True)
class UnrepresentableHeightOfAHeldBaseError(UsageError):
    """
    Raised when the base of a walking robot is held at another height than it was built
    at, and the world cannot take that height over.
    """

    robot_name: str
    """
    Name of the robot whose base is held.
    """

    def error_message(self) -> str:
        return (
            f"The base of {self.robot_name} is held at another height than it was "
            "built at, but its drive's odometry is not localized by a fixed "
            "connection the height could be written into."
        )

    def suggest_correction(self) -> str:
        return (
            "Attach the drive's odometry to its parent by a fixed connection, as "
            "RobotSpecification.spawn does."
        )


@dataclass(kw_only=True)
class NotAWalkingRobotError(UsageError):
    """
    Raised when a simulation is asked for the walking of a robot that does not walk in
    it.
    """

    root_name: str
    """
    Name of the root of the robot asked for.
    """

    def error_message(self) -> str:
        return f"No robot rooted at {self.root_name} walks on legs in this simulation."

    def suggest_correction(self) -> str:
        return (
            "Ask only for robots whose mobile base names a walking controller, in a "
            "simulation started with start_stepped_simulation."
        )


@dataclass(kw_only=True)
class SimulationAlreadyRunningError(UsageError):
    """
    Raised when a simulation is started while it is already running.
    """

    world_name: str
    """
    Name of the root of the world whose simulation was started twice.
    """

    def error_message(self) -> str:
        return (
            f"The simulation of the world rooted at {self.world_name} is already "
            "running."
        )

    def suggest_correction(self) -> str:
        return "Stop the simulation before starting it again."


@dataclass(kw_only=True)
class SnapshotDoesNotFitSimulationError(UsageError):
    """
    Raised when a simulation is restored from a snapshot of a simulation that was built
    from a different world.
    """

    world_name: str
    """
    Name of the root of the world whose simulation the snapshot was restored into.
    """

    def error_message(self) -> str:
        return (
            f"The snapshot was not taken of the simulation of the world rooted at "
            f"{self.world_name}: its physics or world state has a different size."
        )

    def suggest_correction(self) -> str:
        return (
            "Restore only snapshots taken of this simulation, after the last change to "
            "its world's model."
        )


@dataclass(kw_only=True)
class ObjectHasNoWidthWithoutCollision(UsageError):
    """
    Raised when the width of an object is asked for, while the object carries no
    collision geometry to measure.
    """

    object_name: PrefixedName
    """
    Name of the body whose width was asked for.
    """

    def error_message(self) -> str:
        return f"{self.object_name} has no collision geometry to measure a width on."

    def suggest_correction(self) -> str:
        return "Give the body collision geometry, or state the width yourself."


@dataclass(kw_only=True)
class WeightlessBranchError(UsageError):
    """
    Raised when the center of mass of a branch of the world is asked for, while no body
    in the branch weighs anything.
    """

    branch_root_name: PrefixedName
    """
    Name of the entity at the root of the branch.
    """

    def error_message(self) -> str:
        return (
            f"No body below {self.branch_root_name} states a mass or has a shape to "
            "weigh it by, so the branch has no center of mass."
        )

    def suggest_correction(self) -> str:
        return "Give the bodies of the branch inertial properties or collision shapes."
