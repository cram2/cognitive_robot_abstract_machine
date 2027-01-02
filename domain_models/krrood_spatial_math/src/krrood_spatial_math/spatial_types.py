"""
The symbolic casadi spatial types of three-dimensional space, such as points, vectors,
rotations, poses, displacements, twists and screw axes given in a frame, the changes
between frames, and how each change acts on a value. Their counterparts on a plane are
in :mod:`krrood_spatial_math.spatial_types_2_dimensional`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy, copy
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from functools import lru_cache

import math
import sys

import casadi as ca
import numpy as np
from typing_extensions import Any, overload, Self, Callable, Generic, TypeVar

import krrood.symbolic_math.symbolic_math as sm
from krrood.adapters.json_serializer import SubclassJSONSerializer
from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.classproperty import classproperty
from krrood.patterns.subclass_safe_generic import DerivedGenericParameter
from krrood.symbolic_math.exceptions import (
    HasFreeVariablesError,
    WrongDimensionsError,
    MathematicalOperation,
    UnsupportedOperationError,
)
from krrood.symbolic_math.symbolic_math import Matrix, to_sx
from krrood_spatial_math.cartesian_frame_3_dimensional import (
    CartesianFrame3Dimensional,
    CartesianFrame3DimensionalReference,
)
from krrood_spatial_math.coordinate_system import (
    GenericAxisCoordinates,
    GenericCartesianFrame,
    GenericCoordinate,
    GenericCoordinateChange,
    GenericCoordinateSystem,
    CoordinateRepresentation,
    CoordinateSystem,
    RigidCoordinateChange,
)
from krrood_spatial_math.line import Line, LineSegment
from krrood_spatial_math.point import Point
from krrood_spatial_math.pose import GenericPose, Orientation, Pose
from krrood_spatial_math.vector import Vector
from krrood_spatial_math.exceptions import (
    InsufficientVectorsError,
    ReferenceFrameMismatchError,
)


class _ConstantMatrixParts(ca.SX, Enum):
    """
    The entries a homogeneous matrix always holds, whatever it represents.

    Assigned as whole rows and columns rather than element by element, because
    :meth:`SymbolicSpatialType._verify_type` runs on every intermediate product and each casadi
    element write costs about as much as the whole slice.
    """

    HOMOGENEOUS_BOTTOM_ROW = [[0.0, 0.0, 0.0, 1.0]]
    """
    The last row every 4x4 homogeneous matrix ends in.
    """

    ZERO_TRANSLATION = [[0.0], [0.0], [0.0]]
    """
    The translation column of a matrix that carries rotation only.
    """


class SpatialFrameKey(StrEnum):
    """
    The entities a spatial type is expressed against.

    Both halves of the serialization name the entity the same way, so the name lives
    here rather than at every place that reads or writes one.
    """

    REFERENCE = "reference_frame"
    """The entity a value is given relative to."""

    CHILD = "child_frame"
    """The entity a transformation points at."""


@dataclass(eq=False, repr=False, kw_only=True)
class SymbolicSpatialType(sm.SymbolicMathType, SubclassJSONSerializer, ABC):
    """
    A symbolic matrix of spatial mathematics, given relative to a
    :class:`~krrood_spatial_math.cartesian_frame_3_dimensional.CartesianFrame3Dimensional`: a value given in
    that frame, or a change into it.
    """

    reference_frame: CartesianFrame3Dimensional | None = field(
        kw_only=True, default=None
    )
    """
    The reference frame associated with the object.

    Can be None if no reference frame is required or applicable.
    """

    @classmethod
    @abstractmethod
    def get_change_type(cls) -> type[SymbolicSpatialChange]:
        """
        :return: The kind of change that re-expresses this kind of value or change in
            another frame of its kind.
        """

    def transform(
        self,
        *,
        target_frame_T_reference_frame: HomogeneousTransformationMatrix3Dimensional,
    ) -> Self:
        """
        This object re-expressed in ``target_frame_T_reference_frame``'s reference
        frame, which :meth:`get_change_type` takes as a change between frames of its
        kind.

        :param target_frame_T_reference_frame: The transformation from this object's
            reference frame to the frame it should be expressed in.
        :return: The object in the transformation's reference frame.
        :raises FramesOnDifferentPlanesError: If this object is given on a plane and
            the transformation's frames do not lie on one plane in every state.
        """
        return (
            self.get_change_type().from_transformation(
                transformation=target_frame_T_reference_frame
            )
            @ self
        )

    def ensure_same_reference_frame(
        self, *, other: SymbolicSpatialType, context: str
    ) -> None:
        """
        :param other: A value combined with this one, whose coordinates must be given in
            the same frame.
        :param context: What ``other`` is to the operation, for the error message.
        :raises ReferenceFrameMismatchError: If both values have a reference frame and
            the frames differ.
        """
        if (
            self.reference_frame is not None
            and other.reference_frame is not None
            and other.reference_frame is not self.reference_frame
        ):
            raise ReferenceFrameMismatchError(
                expected_frame=self.reference_frame,
                actual_frame=other.reference_frame,
                context=context,
            )

    def to_json(self, **kwargs) -> dict[str, Any]:
        """
        The json of a spatial type: the frames it is expressed in, and its value, as
        numbers if it is constant and as the expression computing it otherwise.
        """
        result = super().to_json(**kwargs)
        self._frames_to_json(data=result)
        if self.is_constant():
            result.update(self._constant_to_json())
        else:
            result[sm.SymbolicMathJSONKey.EXPRESSION] = (
                sm.ExpressionGraph.from_expression(expression=self).to_json(**kwargs)
            )
        return result

    def _frames_to_json(self, *, data: dict[str, Any]) -> None:
        """
        Put references to the frames this value is expressed in into its json.

        :param data: The json of this value.
        """
        if self.reference_frame is not None:
            CartesianFrame3DimensionalReference(
                subject=SpatialFrameKey.REFERENCE
            ).write(data=data, identified_object=self.reference_frame)

    def _constant_to_json(self) -> dict[str, Any]:
        """
        :return: The json entries holding the numbers of this constant value: its
            matrix entries.
        """
        return {
            "data": self.to_np().tolist(),
        }

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        """
        Extends :meth:`SubclassJSONSerializer._from_json` by reading a constant value
        from its numbers and a symbolic one from its expression graph.
        """
        if sm.SymbolicMathJSONKey.EXPRESSION not in data:
            return cls._from_constant_json(data=data, **kwargs)
        result = sm.ExpressionGraph.from_json(
            data=data[sm.SymbolicMathJSONKey.EXPRESSION], **kwargs
        ).to_expression(expression_type=cls)
        result._frames_from_json(data=data, **kwargs)
        return result

    def _frames_from_json(self, *, data: dict[str, Any], **kwargs: Any) -> None:
        """
        Set the frames this value is expressed in from references in its json.

        :param data: The json of this value.
        :param kwargs: The kwargs of the ``_from_json`` that is reading it.
        """
        self.reference_frame = self._parse_optional_frame_from_json(
            data=data, frame=SpatialFrameKey.REFERENCE, **kwargs
        )

    @classmethod
    @abstractmethod
    def _from_constant_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        """
        :param data: The json of a constant value, as :meth:`_constant_to_json` wrote it.
        :param kwargs: The kwargs of the ``_from_json`` that is reading it.
        :return: The constant value.
        """

    @classmethod
    def _parse_optional_frame_from_json(
        cls, *, data: dict[str, Any], frame: SpatialFrameKey, **kwargs: Any
    ) -> CartesianFrame3Dimensional | None:
        """
        Resolve a kinematic structure entity a serialized spatial type refers to.

        :param data: parsed JSON data
        :param frame: which of its frames the spatial type is asked for
        :param kwargs: addition kwargs of _from_json
        :return: None if the spatial type refers to no such entity.
        """
        reference = CartesianFrame3DimensionalReference(subject=frame)
        if not data.get(reference.id_key):
            return None
        return reference.resolve(data=data, **kwargs)

    @staticmethod
    def _ensure_consistent_frame(
        *,
        spatial_objects: list[SymbolicSpatialType | None],
    ) -> CartesianFrame3Dimensional | None:
        """
        Ensures that all provided spatial objects have a consistent reference frame.

        If a mismatch in the reference frames is detected among the non-null spatial
        objects, an exception is raised. If the list contains only null objects, None is
        returned.

        This method is primarily used to validate the reference frames of spatial
        objects before proceeding with further operations.

        :param spatial_objects: A list containing zero or more spatial objects, which
            can either be instances of ReferenceFrameMixin or None.
        :return: The common reference frame of the spatial objects if consistent, or
            None if no valid reference frame exists.
        :raises SpatialTypesError: Raised when the reference frames of provided input
            spatial objects are inconsistent.
        """
        reference_frame = None
        for spatial_object in spatial_objects:
            if (
                spatial_object is not None
                and spatial_object.reference_frame is not None
            ):
                if reference_frame is None:
                    reference_frame = spatial_object.reference_frame
                    continue
                if reference_frame != spatial_object.reference_frame:
                    raise ReferenceFrameMismatchError(
                        expected_frame=reference_frame,
                        actual_frame=spatial_object.reference_frame,
                        context=f"input parameter of type {type(spatial_object).__name__}",
                    )
        return reference_frame

    def _copy_with_data(self, *, data: ca.SX) -> Self:
        """
        Build a copy of this spatial object around already-copied matrix data.

        Bypasses the constructor: `data` comes from an object of this very type, so it
        already satisfies :meth:`_verify_type`, and it contains the same free variables,
        which are carried over rather than re-derived from the expression graph.

        :param data: The copied matrix data the result takes ownership of.
        :return: A copy of this object holding `data`.
        """
        result = type(self).__new__(type(self))
        result._casadi_sx = data
        result.reference_frame = self.reference_frame
        result.pinned_free_variables = self.pinned_free_variables
        return result

    def __deepcopy__(self, memo) -> Self:
        """
        Copy the matrix, but share the frames.

        Frames are references to kinematic structure entities, which belong to the world
        rather than to this object, so a deep copy must not duplicate them.
        """
        if id(self) in memo:
            return memo[id(self)]
        with sm.CasadiLock():
            result = self._copy_with_data(data=deepcopy(self.casadi_sx))
        memo[id(self)] = result
        return result


GenericSpatialType = TypeVar("GenericSpatialType", bound=SymbolicSpatialType)
"""
The kind of symbolic spatial value or change a method returns unchanged in type, such as
the value a frame expresses in its own coordinates.
"""


@dataclass(eq=False, repr=False, kw_only=True)
class SymbolicSpatialChange(
    SymbolicSpatialType,
    RigidCoordinateChange[GenericCartesianFrame, sm.Scalar],
    ABC,
):
    """
    A rigid change, as a symbolic matrix, of coordinates given in a frame derived from
    its :attr:`child_frame` into the same kind of frame derived from its
    :attr:`~SymbolicSpatialType.reference_frame`.
    """

    child_frame: CartesianFrame3Dimensional | None = field(kw_only=True, default=None)
    """
    The frame the coordinates this change acts on are given in.
    """

    @classmethod
    def get_change_type(cls) -> type[Self]:
        return cls

    @classmethod
    @abstractmethod
    def from_transformation(
        cls, *, transformation: HomogeneousTransformationMatrix3Dimensional
    ) -> SymbolicSpatialChange:
        """
        :param transformation: A change between two three-dimensional frames.
        :return: The same change, between the frames of this kind that its frames fix.
        """

    def _frames_to_json(self, *, data: dict[str, Any]) -> None:
        """
        Differs from :meth:`SymbolicSpatialType._frames_to_json` by also writing a reference
        to :attr:`child_frame`, when there is one.
        """
        super()._frames_to_json(data=data)
        if self.child_frame is not None:
            CartesianFrame3DimensionalReference(subject=SpatialFrameKey.CHILD).write(
                data=data, identified_object=self.child_frame
            )

    def _frames_from_json(self, *, data: dict[str, Any], **kwargs: Any) -> None:
        """
        Differs from :meth:`SymbolicSpatialType._frames_from_json` by also reading
        :attr:`child_frame`.
        """
        super()._frames_from_json(data=data, **kwargs)
        self.child_frame = self._parse_optional_frame_from_json(
            data=data, frame=SpatialFrameKey.CHILD, **kwargs
        )

    def _copy_with_data(self, *, data: ca.SX) -> Self:
        """
        Differs from :meth:`SymbolicSpatialType._copy_with_data` by keeping
        :attr:`child_frame` on the copy.
        """
        result = super()._copy_with_data(data=data)
        result.child_frame = self.child_frame
        return result

    def apply_to_homogeneous_coordinates(
        self, *, homogeneous_coordinates: tuple[sm.ScalarData, ...]
    ) -> tuple[sm.Scalar, ...]:
        moved = ca.mtimes(self.casadi_sx, sm.to_sx(list(homogeneous_coordinates)))
        return tuple(
            sm.Scalar.from_casadi_sx(casadi_sx=moved[row])
            for row in range(moved.shape[0])
        )

    def express_axis_coordinates(
        self, *, value: GenericAxisCoordinates
    ) -> GenericAxisCoordinates:
        """
        Multiplies a symbolic value's stored coordinates as one matrix product, unlike
        :meth:`~krrood_spatial_math.coordinate_system.AffineCoordinateChange.express_axis_coordinates`.
        """
        if not isinstance(value, SymbolicSpatialValue):
            return super().express_axis_coordinates(value=value)
        stored = value.casadi_sx
        stored_rows = stored.size1()
        if stored_rows == self.casadi_sx.size1():
            moved = ca.mtimes(self.casadi_sx, stored)
        else:
            moved = ca.mtimes(
                self.casadi_sx, ca.vertcat(stored, int(value.has_position))
            )[:stored_rows]
        result = type(value).from_casadi_sx(casadi_sx=moved)
        result.reference_frame = self.reference_frame
        return result

    def express_pose(self, *, value: GenericPose) -> GenericPose:
        """
        Multiplies a symbolic pose stored as this change's matrix in one product, unlike
        :meth:`~krrood_spatial_math.coordinate_system.RigidCoordinateChange.express_pose`.
        """
        if not (
            isinstance(value, SymbolicSpatialValue)
            and value.casadi_sx.shape == self.casadi_sx.shape
        ):
            return super().express_pose(value=value)
        result = type(value).from_casadi_sx(
            casadi_sx=ca.mtimes(self.casadi_sx, value.casadi_sx)
        )
        result.reference_frame = self.reference_frame
        return result

    def apply_transformation(self, *, transformation: SymbolicSpatialChange) -> Self:
        """
        :param transformation: A change of this kind whose child frame is this change's
            reference frame.
        :return: The change that applies this change and then ``transformation``, of
            the more specific type of the two, such as a rotation for two rotations.
        """
        composed_type = (
            type(self)
            if isinstance(transformation, type(self))
            else type(transformation)
        )
        result = composed_type.from_casadi_sx(
            casadi_sx=ca.mtimes(transformation.casadi_sx, self.casadi_sx)
        )
        result.reference_frame = transformation.reference_frame
        result.child_frame = self.child_frame
        return result

    def ensure_acts_on(self, *, operand: Any) -> None:
        """
        :param operand: A value or change this change is applied to.
        :raises UnsupportedOperationError: If ``operand`` is neither a value nor a
            change, or is given in another kind of frame than this change's.
        :raises ReferenceFrameMismatchError: If ``operand`` is given in a frame other
            than this change's child frame.
        """
        if not (
            isinstance(operand, (CoordinateRepresentation, SymbolicSpatialChange))
            and operand.get_type_of_generic_parameter(parameter=GenericCoordinateSystem)
            is self.get_type_of_generic_parameter(parameter=GenericCoordinateSystem)
        ):
            raise UnsupportedOperationError(
                operation=MathematicalOperation.MATRIX_MULTIPLICATION,
                left=self,
                right=operand,
            )
        if isinstance(operand, SymbolicSpatialType):
            operand_frame = operand.reference_frame
        elif operand.coordinate_system is not None:
            operand_frame = operand.coordinate_system.frame_3_dimensional
        else:
            operand_frame = None
        if (
            self.child_frame is not None
            and operand_frame is not None
            and operand_frame is not self.child_frame
        ):
            raise ReferenceFrameMismatchError(
                expected_frame=self.child_frame,
                actual_frame=operand_frame,
                context=f"the {type(operand).__name__} this change is applied to",
            )


@dataclass(eq=False, repr=False, kw_only=True)
class SymbolicSpatialValue(
    SymbolicSpatialType,
    CoordinateRepresentation,
    Generic[GenericCoordinateChange],
    ABC,
):
    """
    A value, as a symbolic matrix, such as a point or a pose, given relative to its
    :attr:`~SymbolicSpatialType.reference_frame` in a frame of the kind its change type
    changes.

    .. note::
        The type parameter is the change type, which fixes the kind of frame and the
        coordinate type, so a value and the changes that re-express it always share
        them.
    """

    @classproperty
    def derived_generic_parameters(cls) -> tuple[DerivedGenericParameter, ...]:
        """
        The kind of frame and the coordinate type, read from the change type.
        """
        return (
            DerivedGenericParameter(
                parameter=GenericCoordinateSystem, source=GenericCoordinateChange
            ),
            DerivedGenericParameter(
                parameter=GenericCoordinate, source=GenericCoordinateChange
            ),
        )

    @classmethod
    def get_change_type(cls) -> type[SymbolicSpatialChange]:
        return cls.get_type_of_generic_parameter(parameter=GenericCoordinateChange)

    @property
    def coordinate_system(self) -> CoordinateSystem | None:
        """
        The frame of this value's kind that its reference frame fixes; ``None`` for a
        value without a reference frame.
        """
        if self.reference_frame is None:
            return None
        frame_kind = self.get_type_of_generic_parameter(
            parameter=GenericCoordinateSystem
        )
        return frame_kind.from_frame_3_dimensional(frame=self.reference_frame)

    @classmethod
    def from_constructor_arguments(
        cls,
        *,
        coordinate_system: CoordinateSystem | None,
        **constructor_arguments: Any,
    ) -> Self:
        """
        Gives the new value the 3D frame ``coordinate_system`` lies on as its
        ``reference_frame``, where
        :meth:`~krrood_spatial_math.coordinate_system.CoordinateRepresentation.from_constructor_arguments`
        passes ``coordinate_system`` itself.
        """
        return cls(
            reference_frame=(
                None
                if coordinate_system is None
                else coordinate_system.frame_3_dimensional
            ),
            **constructor_arguments,
        )


@dataclass(eq=False, repr=False, kw_only=True)
class SymbolicSpatialVector(SymbolicSpatialValue[GenericCoordinateChange], Vector, ABC):
    """
    A vector, as a symbolic column of its coordinates, given in a Cartesian frame of the
    kind its change type changes.
    """

    def _measure_inner_product(self, *, other: Self) -> sm.Scalar:
        """
        The inner product of its Euclidean space, as one symbolic expression of both
        columns, which :meth:`~krrood_spatial_math.vector.Vector._measure_inner_product`
        builds coordinate by coordinate.
        """
        return sm.Scalar.from_casadi_sx(
            casadi_sx=ca.dot(self.casadi_sx, other.casadi_sx)
        )

    def norm(self) -> sm.Scalar:
        """
        The length :meth:`~krrood_spatial_math.vector.Vector.norm` gives, as one symbolic
        expression of the column.
        """
        return sm.Scalar.from_casadi_sx(casadi_sx=ca.norm_2(self.casadi_sx))


@dataclass(eq=False, init=False, repr=False, kw_only=True)
class HomogeneousTransformationMatrix3Dimensional(
    SymbolicSpatialChange[CartesianFrame3Dimensional],
):
    """
    A 4x4 change of coordinates from its :attr:`child_frame` into its
    :attr:`reference_frame`, never a value given in a frame: that is a
    :class:`Pose3Dimensional`.

    .. warning::
        The matrix must be rigid: its upper left 3x3 block a rotation and its last row
        ``[0, 0, 0, 1]``. :meth:`inverse` is wrong for a matrix that scales or shears.
    """

    def __init__(
        self,
        data: sm.MatrixData | None = None,
        reference_frame: CartesianFrame3Dimensional | None = None,
        child_frame: CartesianFrame3Dimensional | None = None,
    ):
        """
        :param data: A 4x4 matrix of some form that represents the rotation matrix.
        """
        self.reference_frame = reference_frame
        self.child_frame = child_frame
        if data is None:
            self._casadi_sx = ca.SX.eye(4)
        elif isinstance(data, SymbolicSpatialType):
            # create a copy if data is a spatial type, because they are often still being used
            self.casadi_sx = copy(data.casadi_sx)
        else:
            self.casadi_sx = sm.to_sx(data)
        super().__post_init__()

    @property
    def source_coordinate_system(self) -> CartesianFrame3Dimensional | None:
        """
        The frame this change takes coordinates from: its :attr:`child_frame`.
        """
        return self.child_frame

    @property
    def target_coordinate_system(self) -> CartesianFrame3Dimensional | None:
        """
        The frame this change takes coordinates into: its :attr:`reference_frame`.
        """
        return self.reference_frame

    def _verify_type(self):
        if self.shape != (4, 4):
            raise WrongDimensionsError(
                expected_dimensions=(4, 4), actual_dimensions=self.shape
            )
        self[3, :] = _ConstantMatrixParts.HOMOGENEOUS_BOTTOM_ROW

    @classmethod
    def _from_constant_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        reference_frame = cls._parse_optional_frame_from_json(
            data=data, frame=SpatialFrameKey.REFERENCE, **kwargs
        )
        child_frame = cls._parse_optional_frame_from_json(
            data=data, frame=SpatialFrameKey.CHILD, **kwargs
        )
        return cls.from_xyz_quaternion(
            pos_x=data["position"][0],
            pos_y=data["position"][1],
            pos_z=data["position"][2],
            quat_x=data["rotation"][0],
            quat_y=data["rotation"][1],
            quat_z=data["rotation"][2],
            quat_w=data["rotation"][3],
            reference_frame=reference_frame,
            child_frame=child_frame,
        )

    @classmethod
    def create_with_variables(
        cls, *, name: str, resolver: Callable[[], np.ndarray] | None = None
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Creates a TransformationMatrix object with float variables variables in all
        relevant entries.

        :param name: Name for the variables.
        :param resolver: Callable that returns the actual transformation matrix when
            called.
        :return: TransformationMatrix object with float variables.
        """
        transformation_matrix = []
        for row in range(3):
            column_variables = []
            for column in range(4):
                variable = sm.FloatVariable(
                    name=f"{cls.__name__}_{name}[{row},{column}]",
                )
                column_variables.append(variable)
                if resolver is not None:
                    variable.resolve = lambda: resolver()[row, column]
            transformation_matrix.append(column_variables)
        transformation_matrix.append([0, 0, 0, 1])
        return HomogeneousTransformationMatrix3Dimensional(transformation_matrix)

    def _constant_to_json(self) -> dict[str, Any]:
        return {
            "position": self.position.to_np().tolist(),
            "rotation": self.quaternion.to_np().tolist(),
        }

    @classmethod
    def from_point_rotation_matrix(
        cls,
        *,
        point: Point3Dimensional | None = None,
        rotation_matrix: RotationMatrix | None = None,
        reference_frame: CartesianFrame3Dimensional | None = None,
        child_frame: CartesianFrame3Dimensional | None = None,
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Constructs a TransformationMatrix object from a given point, a rotation matrix,
        a reference frame, and a child frame.

        :param point: The 3D point used to set the translation part of the
            transformation matrix. If None, no translation is applied.
        :param rotation_matrix: The rotation matrix defines the rotational component of
            the transformation. If None, the identity matrix is assumed.
        :param reference_frame: The reference frame for the transformation matrix. It
            specifies the parent coordinate system.
        :param child_frame: The child or target frame for the transformation. It
            specifies the target coordinate system.
        :return: A `TransformationMatrix` instance initialized with the provided
            parameters or default values.
        """
        if reference_frame is None:
            reference_frame = cls._ensure_consistent_frame(
                spatial_objects=[point, rotation_matrix]
            )

        if rotation_matrix is None:
            a_T_b = HomogeneousTransformationMatrix3Dimensional(
                reference_frame=reference_frame, child_frame=child_frame
            )
        else:
            a_T_b = HomogeneousTransformationMatrix3Dimensional(
                data=rotation_matrix,
                reference_frame=reference_frame,
                child_frame=child_frame,
            )
        if point is not None:
            a_T_b._casadi_sx[0, 3] = point._casadi_sx[0]
            a_T_b._casadi_sx[1, 3] = point._casadi_sx[1]
            a_T_b._casadi_sx[2, 3] = point._casadi_sx[2]
        return a_T_b

    @classmethod
    def from_xyz_rpy(
        cls,
        *,
        x: sm.ScalarData = 0,
        y: sm.ScalarData = 0,
        z: sm.ScalarData = 0,
        roll: sm.ScalarData = 0,
        pitch: sm.ScalarData = 0,
        yaw: sm.ScalarData = 0,
        reference_frame: CartesianFrame3Dimensional | None = None,
        child_frame: CartesianFrame3Dimensional | None = None,
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Creates a TransformationMatrix object from position (x, y, z) and Euler angles
        (roll, pitch, yaw) values. The function also accepts optional reference and
        child frame parameters.

        :param x: The x-coordinate of the position
        :param y: The y-coordinate of the position
        :param z: The z-coordinate of the position
        :param roll: The rotation around the x-axis
        :param pitch: The rotation around the y-axis
        :param yaw: The rotation around the z-axis
        :param reference_frame: The reference frame for the transformation
        :param child_frame: The child frame associated with the transformation
        :return: A TransformationMatrix object created using the provided position and
            orientation values
        """
        p = Point3Dimensional(x=x, y=y, z=z)
        r = RotationMatrix.from_rpy(roll=roll, pitch=pitch, yaw=yaw)
        return cls.from_point_rotation_matrix(
            point=p,
            rotation_matrix=r,
            reference_frame=reference_frame,
            child_frame=child_frame,
        )

    @classmethod
    def from_xyz_quaternion(
        cls,
        *,
        pos_x: sm.ScalarData = 0,
        pos_y: sm.ScalarData = 0,
        pos_z: sm.ScalarData = 0,
        quat_x: sm.ScalarData = 0,
        quat_y: sm.ScalarData = 0,
        quat_z: sm.ScalarData = 0,
        quat_w: sm.ScalarData = 1,
        reference_frame: CartesianFrame3Dimensional | None = None,
        child_frame: CartesianFrame3Dimensional | None = None,
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Creates a `TransformationMatrix` instance from the provided position coordinates
        and quaternion values representing rotation. This method constructs a 3D point
        for the position and a rotation matrix derived from the quaternion, and
        initializes the transformation matrix with these along with optional reference
        and child frame entities.

        :param pos_x: X coordinate of the position in space.
        :param pos_y: Y coordinate of the position in space.
        :param pos_z: Z coordinate of the position in space.
        :param quat_w: W component of the quaternion representing rotation.
        :param quat_x: X component of the quaternion representing rotation.
        :param quat_y: Y component of the quaternion representing rotation.
        :param quat_z: Z component of the quaternion representing rotation.
        :param reference_frame: Optional reference frame for the transformation matrix.
        :param child_frame: Optional child frame for the transformation matrix.
        :return: A `TransformationMatrix` object constructed from the given parameters.
        """
        p = Point3Dimensional(x=pos_x, y=pos_y, z=pos_z)
        r = RotationMatrix.from_quaternion(
            quaternion=Quaternion(w=quat_w, x=quat_x, y=quat_y, z=quat_z)
        )
        return cls.from_point_rotation_matrix(
            point=p,
            rotation_matrix=r,
            reference_frame=reference_frame,
            child_frame=child_frame,
        )

    @classmethod
    def from_xyz_axis_angle(
        cls,
        *,
        x: sm.ScalarData = 0,
        y: sm.ScalarData = 0,
        z: sm.ScalarData = 0,
        axis: Vector3Dimensional | sm.NumericalVector = None,
        angle: sm.ScalarData = 0,
        reference_frame: CartesianFrame3Dimensional | None = None,
        child_frame: CartesianFrame3Dimensional | None = None,
    ) -> Self:
        """
        Creates an instance of the class from x, y, z coordinates, axis and angle.

        This class method generates an object using provided spatial coordinates and a
        rotation defined by an axis and angle. The resulting object is defined with a
        specified reference frame and child frame.

        :param x: Initial x-coordinate.
        :param y: Initial y-coordinate.
        :param z: Initial z-coordinate.
        :param axis: Vector defining the axis of rotation. Defaults to Vector3Dimensional(0, 0, 1)
            if not specified.
        :param angle: Angle of rotation around the specified axis, in radians.
        :param reference_frame: Reference frame entity to be associated with the object.
        :param child_frame: Child frame entity associated with the object.
        :return: An instance of the class with the specified transformations applied.
        """
        if axis is None:
            axis = Vector3Dimensional(0, 0, 1)
        elif not isinstance(axis, Vector3Dimensional):
            axis = Vector3Dimensional.from_iterable(data=axis)
        rotation_matrix = RotationMatrix.from_axis_angle(
            axis_angle=AxisAngle(axis=axis, angle=angle)
        )
        point = Point3Dimensional(x=x, y=y, z=z)
        return cls.from_point_rotation_matrix(
            point=point,
            rotation_matrix=rotation_matrix,
            reference_frame=reference_frame,
            child_frame=child_frame,
        )

    @property
    def x(self) -> sm.Scalar:
        """
        The x-coordinate of the child frame's origin in the reference frame.
        """
        return self[0, 3]

    @property
    def y(self) -> sm.Scalar:
        """
        The y-coordinate of the child frame's origin in the reference frame.
        """
        return self[1, 3]

    @property
    def z(self) -> sm.Scalar:
        """
        The z-coordinate of the child frame's origin in the reference frame.
        """
        return self[2, 3]

    def dot(self, *, other: GenericSpatialType) -> GenericSpatialType:
        """
        This transformation applied to ``other``, a value given in its child frame or a
        change into it.

        :param other: The value or change this transformation is applied to.
        :return: ``other``, given in this transformation's reference frame.
        :raises UnsupportedOperationError: If this transformation does not act on
            ``other``.
        :raises ReferenceFrameMismatchError: If ``other`` is given in a frame other than
            this transformation's child frame.
        """
        self.ensure_acts_on(operand=other)
        return other.apply_transformation(transformation=self)

    def __matmul__(self, other: GenericSpatialType) -> GenericSpatialType:
        return self.dot(other=other)

    @classmethod
    def from_transformation(
        cls, *, transformation: HomogeneousTransformationMatrix3Dimensional
    ) -> HomogeneousTransformationMatrix3Dimensional:
        return transformation

    def inverse(self) -> HomogeneousTransformationMatrix3Dimensional:
        inv = HomogeneousTransformationMatrix3Dimensional(
            child_frame=self.reference_frame, reference_frame=self.child_frame
        )
        inv[:3, :3] = self[:3, :3].T
        inv[:3, 3] = (-inv[:3, :3]).dot(other=self[:3, 3])
        return inv

    @staticmethod
    def invert_numeric_matrix(*, f1_T_f2: np.ndarray) -> np.ndarray:
        """
        Invert a numeric rigid homogeneous transformation without building a symbolic
        expression.

        :param f1_T_f2: A 4x4 rigid homogeneous transformation from frame f2 to f1.
        :return: f2_T_f1, a new 4x4 array of the same dtype.
        """
        R = f1_T_f2[:3, :3]
        t = f1_T_f2[:3, 3]
        Rt = R.T
        f2_T_f1 = np.empty((4, 4), dtype=f1_T_f2.dtype)
        f2_T_f1[:3, :3] = Rt
        f2_T_f1[:3, 3] = -Rt @ t
        f2_T_f1[3] = [0, 0, 0, 1]
        return f2_T_f1

    @property
    def position(self) -> Point3Dimensional:
        """
        :return: The translation this transformation is composed of.
        """
        result = Point3Dimensional.from_casadi_sx(casadi_sx=self.casadi_sx[:4, 3])
        result.reference_frame = self.reference_frame
        return result

    @property
    def translation(self) -> Vector3Dimensional:
        return Vector3Dimensional(
            x=self.x, y=self.y, z=self.z, reference_frame=self.reference_frame
        )

    @property
    def quaternion(self) -> Quaternion:
        """
        :return: The rotation this transformation is composed of.
        """
        return self.rotation_matrix.quaternion

    @property
    def axis_angle(self) -> AxisAngle:
        """
        :return: The rotation this transformation is composed of.
        """
        return self.rotation_matrix.axis_angle

    @property
    def rotation_matrix(self) -> RotationMatrix:
        """
        :return: The orientation of the child frame, given in the reference frame.
        """
        return RotationMatrix(data=self, reference_frame=self.reference_frame)

    @property
    def rotation(self) -> HomogeneousTransformationMatrix3Dimensional:
        """
        This change without its translation. It has no child frame: it turns
        directions given in the child frame, but moves no position given there into
        the reference frame.
        """
        result = HomogeneousTransformationMatrix3Dimensional(
            data=self, reference_frame=self.reference_frame
        )
        result[:3, 3] = _ConstantMatrixParts.ZERO_TRANSLATION
        return result

    @property
    def keeps_x_y_plane(self) -> bool:
        """
        Whether this change maps the x-y plane of its child frame onto that of its
        reference frame, z-axes pointing the same way, for every value of its variables:
        the child's z-axis is the reference's and its origin lies at height zero.
        """
        child_z_axis = self.casadi_sx[:3, 2]
        origin_height = self.casadi_sx[2, 3]
        if not (child_z_axis.is_constant() and origin_height.is_constant()):
            return False
        return bool(
            np.allclose(
                ca.DM(child_z_axis).full().ravel(), Vector3Dimensional.Z().to_np()[:3]
            )
            and np.isclose(float(origin_height), 0)
        )

    @property
    def pose(self) -> Pose3Dimensional:
        """
        :return: The pose this transformation moves its reference frame to.
        """
        result = Pose3Dimensional.from_casadi_sx(casadi_sx=copy(self.casadi_sx))
        result.reference_frame = self.reference_frame
        result.pinned_free_variables = list(self.pinned_free_variables)
        return result

    def copy_with_new_reference_frames(
        self,
        *,
        new_reference_frame: CartesianFrame3Dimensional,
        new_child_frame: CartesianFrame3Dimensional | None,
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Copies the transformation matrix and changes the reference and child frames.
        """
        return HomogeneousTransformationMatrix3Dimensional(
            data=deepcopy(self.casadi_sx),
            reference_frame=new_reference_frame,
            child_frame=new_child_frame,
        )

    def __hash__(self):
        if self.is_constant():
            return hash(
                (
                    *self.position.to_np().tolist(),
                    *self.quaternion.to_np().tolist(),
                    self.reference_frame,
                )
            )
        return super().__hash__()


@dataclass(eq=False, init=False, repr=False, kw_only=True)
class RotationMatrix(
    SymbolicSpatialValue[HomogeneousTransformationMatrix3Dimensional],
    Orientation,
):
    """
    An orientation as the 3x3 matrix whose columns are the oriented frame's axes, given
    in its reference frame, stored in the upper left block of a 4x4 matrix.
    """

    def __init__(
        self,
        data: sm.MatrixData | None = None,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ):
        """
        :param data: A matrix whose upper left 3x3 block is the rotation; any
            translation it holds is dropped.
        :param reference_frame: The frame the orientation is given in.
        """
        self.reference_frame = reference_frame
        if data is None:
            self._casadi_sx = ca.SX.eye(4)
        else:
            empty_data = to_sx(Matrix.eye(size=4))
            empty_data[:3, :3] = sm.to_sx(data)[:3, :3]
            self._casadi_sx = empty_data
        super().__post_init__()

    def _verify_type(self):
        if self.shape != (4, 4):
            raise WrongDimensionsError(
                expected_dimensions=(4, 4), actual_dimensions=self.shape
            )
        self[:3, 3] = _ConstantMatrixParts.ZERO_TRANSLATION
        self[3, :] = _ConstantMatrixParts.HOMOGENEOUS_BOTTOM_ROW

    @classmethod
    def _from_constant_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        """
        A rotation matrix is stored as its quaternion alone.
        """
        return cls.from_quaternion(
            quaternion=Quaternion.from_iterable(
                data=data["quaternion"],
                reference_frame=cls._parse_optional_frame_from_json(
                    data=data, frame=SpatialFrameKey.REFERENCE, **kwargs
                ),
            )
        )

    def _constant_to_json(self) -> dict[str, Any]:
        return {
            "quaternion": self.quaternion.to_np().tolist(),
        }

    @classmethod
    def from_axis_angle(cls, *, axis_angle: AxisAngle) -> RotationMatrix:
        """
        Conversion of unit axis and angle to 4x4 rotation matrix according to:
        https://www.euclideanspace.com/maths/geometry/rotations/conversions/angleToMatrix/index.htm

        :param axis_angle: The rotation to convert.
        :return: The rotation matrix, expressed in the frame of the axis angle.
        """
        # use casadi to prevent a bunch of sm.SymbolicMathType.__init__.py calls
        axis = axis_angle.casadi_sx[:3]
        angle = axis_angle.casadi_sx[3]
        ct = ca.cos(angle)
        st = ca.sin(angle)
        vt = 1 - ct
        m_vt = axis * vt
        m_st = axis * st
        m_vt_0_ax = (m_vt[0] * axis)[1:]
        m_vt_1_2 = m_vt[1] * axis[2]
        s = ca.SX.eye(4)
        ct__m_vt__axis = ct + m_vt * axis
        s[0, 0] = ct__m_vt__axis[0]
        s[0, 1] = -m_st[2] + m_vt_0_ax[0]
        s[0, 2] = m_st[1] + m_vt_0_ax[1]
        s[1, 0] = m_st[2] + m_vt_0_ax[0]
        s[1, 1] = ct__m_vt__axis[1]
        s[1, 2] = -m_st[0] + m_vt_1_2
        s[2, 0] = -m_st[1] + m_vt_0_ax[1]
        s[2, 1] = m_st[0] + m_vt_1_2
        s[2, 2] = ct__m_vt__axis[2]
        return cls(s, reference_frame=axis_angle.reference_frame)

    @classmethod
    def _from_constant_quaternion(cls, *, quaternion: Quaternion) -> RotationMatrix:
        """
        Build a rotation matrix from a constant (fully numeric) quaternion.

        Uses numpy arithmetic instead of the symbolic CasADi path.  The symbolic path in
        :meth:`from_quaternion` constructs ~36 CasADi sub-expressions even for constant
        inputs; evaluating them in numpy is an order of magnitude faster and covers the
        common case for values loaded from a database.

        :param quaternion: Quaternion whose underlying CasADi expression satisfies
            ``quaternion.is_constant()``.
        :return: The corresponding rotation matrix.
        """
        x, y, z, w = quaternion.to_np().ravel()
        x2, y2, z2, w2 = x * x, y * y, z * z, w * w
        data = np.array(
            [
                [w2 + x2 - y2 - z2, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y, 0],
                [2 * x * y + 2 * w * z, w2 - x2 + y2 - z2, 2 * y * z - 2 * w * x, 0],
                [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, w2 - x2 - y2 + z2, 0],
                [0, 0, 0, 1],
            ]
        )
        return cls(data=data, reference_frame=quaternion.reference_frame)

    @classmethod
    def from_quaternion(cls, *, quaternion: Quaternion) -> RotationMatrix:
        """
        Unit quaternion to 4x4 rotation matrix according to:
        https://github.com/orocos/orocos_kinematics_dynamics/blob/master/orocos_kdl/src/frames.cpp#L167
        """
        if quaternion.is_constant():
            return cls._from_constant_quaternion(quaternion=quaternion)
        x = quaternion[0]
        y = quaternion[1]
        z = quaternion[2]
        w = quaternion[3]
        x2 = x * x
        y2 = y * y
        z2 = z * z
        w2 = w * w
        return cls(
            data=[
                [
                    w2 + x2 - y2 - z2,
                    2 * x * y - 2 * w * z,
                    2 * x * z + 2 * w * y,
                    0,
                ],
                [
                    2 * x * y + 2 * w * z,
                    w2 - x2 + y2 - z2,
                    2 * y * z - 2 * w * x,
                    0,
                ],
                [
                    2 * x * z - 2 * w * y,
                    2 * y * z + 2 * w * x,
                    w2 - x2 - y2 + z2,
                    0,
                ],
                [0, 0, 0, 1],
            ],
            reference_frame=quaternion.reference_frame,
        )

    def x_vector(self) -> Vector3Dimensional:
        """
        :return: The first column of the matrix: the x-axis of the oriented frame, given in
            :attr:`reference_frame`.
        """
        return Vector3Dimensional(
            x=self[0, 0],
            y=self[1, 0],
            z=self[2, 0],
            reference_frame=self.reference_frame,
        )

    def y_vector(self) -> Vector3Dimensional:
        """
        :return: The second column of the matrix: the y-axis of the oriented frame, given
            in :attr:`reference_frame`.
        """
        return Vector3Dimensional(
            x=self[0, 1],
            y=self[1, 1],
            z=self[2, 1],
            reference_frame=self.reference_frame,
        )

    def z_vector(self) -> Vector3Dimensional:
        """
        :return: The third column of the matrix: the z-axis of the oriented frame, given in
            :attr:`reference_frame`.
        """
        return Vector3Dimensional(
            x=self[0, 2],
            y=self[1, 2],
            z=self[2, 2],
            reference_frame=self.reference_frame,
        )

    def to_coordinate_change(self) -> HomogeneousTransformationMatrix3Dimensional:
        return HomogeneousTransformationMatrix3Dimensional(
            data=self, reference_frame=self.reference_frame
        )

    @classmethod
    def from_coordinate_change(
        cls, *, change: HomogeneousTransformationMatrix3Dimensional
    ) -> RotationMatrix:
        return change.rotation_matrix

    @property
    def axis_angle(self) -> AxisAngle:
        """
        :return: The rotation this matrix describes.
        """
        return AxisAngle.from_rotation_matrix(rotation_matrix=self)

    @property
    def angle(self) -> sm.Scalar:
        """
        :return: The angle of the rotation around its axis in radians, in [0, pi].
        """
        return self.axis_angle.angle

    @property
    def generic_matrix(self) -> sm.Matrix:
        """
        :return: This rotation matrix as a matrix without spatial semantics.
        """
        return sm.Matrix.from_casadi_sx(casadi_sx=copy(self.casadi_sx))

    @classmethod
    def from_vectors(
        cls,
        *,
        x: Vector3Dimensional | None = None,
        y: Vector3Dimensional | None = None,
        z: Vector3Dimensional | None = None,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ) -> RotationMatrix:
        """
        Create a rotation matrix from 2 or 3 orthogonal vectors.

        If exactly two of x, y, z must be provided. The third will be computed using the cross product.

        Valid combinations:
        - x and y provided: z = x × y
        - x and z provided: y = z × x
        - y and z provided: x = y × z
        - x, y, and z provided: all three used directly
        """
        if x is None and y is None and z is None:
            raise InsufficientVectorsError(x=x, y=y, z=z)
        if x is not None and y is not None and z is None:
            z = x.cross(other=y)
        elif x is not None and y is None and z is not None:
            y = z.cross(other=x)
        elif x is None and y is not None and z is not None:
            x = y.cross(other=z)
        x.scale(a=1)
        y.scale(a=1)
        z.scale(a=1)
        R = cls(
            data=[
                [x[0], y[0], z[0], 0],
                [x[1], y[1], z[1], 0],
                [x[2], y[2], z[2], 0],
                [0, 0, 0, 1],
            ],
            reference_frame=reference_frame,
        )
        return R

    @classmethod
    def from_x_axis(
        cls,
        *,
        x_vector: Vector3Dimensional,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ) -> RotationMatrix:
        """
        Create a rotation matrix from the direction its x-axis points along.

        The y- and z-axis only complete the frame and are otherwise arbitrary.

        :param x_vector: the direction the x-axis should point along
        :param reference_frame: the frame the resulting rotation matrix is expressed in
        :return: a rotation matrix whose x-axis points along ``x``
        """
        # Crossing a direction with a world axis degenerates when the two are parallel, so
        # pick whichever of the X/Y axes yields the better-conditioned (longer) cross
        # product.
        frame_V_cross_x = x_vector.cross(other=Vector3Dimensional.X())
        frame_V_cross_y = x_vector.cross(other=Vector3Dimensional.Y())
        y = Vector3Dimensional.from_iterable(
            data=[
                sm.if_greater(
                    frame_V_cross_x.norm(),
                    frame_V_cross_y.norm(),
                    frame_V_cross_x[i],
                    frame_V_cross_y[i],
                )
                for i in range(3)
            ]
        )
        return cls.from_vectors(x=x_vector, y=y, reference_frame=reference_frame)

    @classmethod
    def from_rpy(
        cls,
        *,
        roll: sm.ScalarData | None = None,
        pitch: sm.ScalarData | None = None,
        yaw: sm.ScalarData | None = None,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ) -> RotationMatrix:
        """
        Conversion of roll, pitch, yaw to 4x4 rotation matrix according to:

        https://github.com/orocos/orocos_kinematics_dynamics/blob/master/orocos_kdl/src/frames.cpp#L167
        """
        roll = 0 if roll is None else roll
        pitch = 0 if pitch is None else pitch
        yaw = 0 if yaw is None else yaw
        # Every sine and cosine is built once, and through ca.SX.unary, because casadi's
        # overloaded functions spend most of their time choosing the overload.
        sin_roll, cos_roll, sin_pitch, cos_pitch, sin_yaw, cos_yaw = (
            sm.Scalar.from_casadi_sx(casadi_sx=ca.SX.unary(operation, sm.to_sx(angle)))
            for angle in (roll, pitch, yaw)
            for operation in (ca.OP_SIN, ca.OP_COS)
        )
        rotation = [
            [
                cos_yaw * cos_pitch,
                (cos_yaw * sin_pitch * sin_roll) - (sin_yaw * cos_roll),
                (sin_yaw * sin_roll) + (cos_yaw * sin_pitch * cos_roll),
            ],
            [
                sin_yaw * cos_pitch,
                (cos_yaw * cos_roll) + (sin_yaw * sin_pitch * sin_roll),
                (sin_yaw * sin_pitch * cos_roll) - (cos_yaw * sin_roll),
            ],
            [-sin_pitch, cos_pitch * sin_roll, cos_pitch * cos_roll],
        ]
        s = ca.SX.eye(4)
        for row_index, row in enumerate(rotation):
            for column_index, entry in enumerate(row):
                s[row_index, column_index] = entry.casadi_sx
        result = cls(reference_frame=reference_frame)
        result.casadi_sx = s
        return result

    def inverse(self) -> RotationMatrix:
        """
        :return: The orientation of the reference frame given in the oriented frame, the
            transpose. The oriented frame is not named, so it has no reference frame.
        """
        return RotationMatrix(self.casadi_sx.T)

    @property
    def rpy(self) -> tuple[sm.Scalar, sm.Scalar, sm.Scalar]:
        """
        :return: roll, pitch, yaw
        """
        i = 0
        j = 1
        k = 2

        cy = sm.sqrt(self[i, i] * self[i, i] + self[j, i] * self[j, i])
        if0 = cy - sm.EPS
        ax = sm.if_greater_zero(
            if0, sm.atan2(self[k, j], self[k, k]), sm.atan2(-self[j, k], self[j, j])
        )
        ay = sm.if_greater_zero(
            if0, sm.atan2(-self[k, i], cy), sm.atan2(-self[k, i], cy)
        )
        az = sm.if_greater_zero(if0, sm.atan2(self[j, i], self[i, i]), sm.Scalar(0))
        return ax, ay, az

    @property
    def quaternion(self) -> Quaternion:
        """
        :return: The rotation this matrix describes.
        """
        return Quaternion.from_rotation_matrix(rotation_matrix=self)

    def normalize(self) -> RotationMatrix:
        """
        :return: This rotation with each of its axes scaled to the length of one.
        """
        result = RotationMatrix(self, reference_frame=self.reference_frame)
        for column in range(3):
            result[:3, column] = result[:3, column].scale(a=1.0)
        return result

    @property
    def T(self) -> RotationMatrix:
        return RotationMatrix(self.casadi_sx.T, reference_frame=self.reference_frame)

    def rotational_distance(self, *, other: RotationMatrix) -> sm.Scalar:
        """
        Calculate the rotational error between two rotation matrices.

        This function computes the angular difference between two rotation matrices by
        computing the dot product of the first matrix and the inverse of the second.
        Subsequently, it generates the angle of the resulting rotation matrix.

        :param other: The second rotation matrix.
        :return: The angular error between the two rotation matrices as an expression.
        """
        return RotationMatrix(ca.mtimes(self.casadi_sx, other.casadi_sx.T)).angle


@dataclass(eq=False, init=False, repr=False, kw_only=True)
class Vector3Dimensional(
    SymbolicSpatialVector[HomogeneousTransformationMatrix3Dimensional],
):
    """
    A vector in 3D space, given in a reference frame.

    .. note:: It is stored as a 4d vector whose last entry is always a 0.
    """

    visualisation_frame: CartesianFrame3Dimensional = field(default=None)
    """
    The frame a visualization draws the vector at; it takes no part in any computation.
    """

    def __init__(
        self,
        x: sm.ScalarData = 0,
        y: sm.ScalarData = 0,
        z: sm.ScalarData = 0,
        reference_frame: CartesianFrame3Dimensional | None = None,
        visualisation_frame: CartesianFrame3Dimensional | None = None,
    ):
        """

        :param x: X-coordinate of the point. Defaults to 0.
        :param y: Y-coordinate of the point. Defaults to 0.
        :param z: Z-coordinate of the point. Defaults to 0.
        :param reference_frame:
        :param visualisation_frame: The reference frame associated with the vector, used for visualization purposes only. Optional.
        It will be visualized at the origin of the vis_frame
        """
        self.casadi_sx = sm.to_sx([x, y, z, 0])
        self.reference_frame = reference_frame
        self.visualisation_frame = visualisation_frame
        super().__post_init__()

    def _verify_type(self):
        if self.shape == (3, 1):
            casadi_sx = ca.SX.zeros(4)
            casadi_sx[:3, 0] = self._casadi_sx
            self._casadi_sx = casadi_sx
        elif self.shape != (4, 1):
            raise WrongDimensionsError(
                expected_dimensions=(4, 1), actual_dimensions=self.shape
            )
        self._casadi_sx[3] = 0

    @classmethod
    def _from_constant_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        reference_frame = cls._parse_optional_frame_from_json(
            data=data, frame=SpatialFrameKey.REFERENCE, **kwargs
        )
        return cls.from_iterable(
            data=data["data"][:3],
            reference_frame=reference_frame,
        )

    @classmethod
    @called_positionally
    def from_iterable(
        cls,
        data: sm.VectorData,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ) -> Vector3Dimensional:
        """
        Creates a :class:`Vector3Dimensional` from 1D array-like data.

        :param data: The array-like data, such as a list, tuple or numpy array.
        :param reference_frame: The frame the result is given in. Taken from `data` if it
            has one and this is not given.
        :return: The :class:`Vector3Dimensional` holding `data`.
        """
        if isinstance(data, SymbolicSpatialType) and reference_frame is None:
            reference_frame = data.reference_frame
        if isinstance(data, Vector3Dimensional) and reference_frame is None:
            visualisation_frame = data.visualisation_frame
        else:
            visualisation_frame = None
        result = cls.from_casadi_sx(casadi_sx=copy(sm.to_sx(data)))
        result.reference_frame = reference_frame
        result.visualisation_frame = visualisation_frame
        return result

    @classmethod
    def X(
        cls, *, reference_frame: CartesianFrame3Dimensional | None = None
    ) -> Vector3Dimensional:
        """
        :return: The unit vector along the x-axis of ``reference_frame``.
        """
        return cls(x=1, y=0, z=0, reference_frame=reference_frame)

    @classmethod
    def Y(
        cls, *, reference_frame: CartesianFrame3Dimensional | None = None
    ) -> Vector3Dimensional:
        """
        :return: The unit vector along the y-axis of ``reference_frame``.
        """
        return cls(x=0, y=1, z=0, reference_frame=reference_frame)

    @classmethod
    def Z(
        cls, *, reference_frame: CartesianFrame3Dimensional | None = None
    ) -> Vector3Dimensional:
        """
        :return: The unit vector along the z-axis of ``reference_frame``.
        """
        return cls(x=0, y=0, z=1, reference_frame=reference_frame)

    @classmethod
    def NEGATIVE_X(
        cls, *, reference_frame: CartesianFrame3Dimensional | None = None
    ) -> Vector3Dimensional:
        """
        :return: The unit vector against the x-axis of ``reference_frame``.
        """
        return cls(x=-1, y=0, z=0, reference_frame=reference_frame)

    @classmethod
    def NEGATIVE_Y(
        cls, *, reference_frame: CartesianFrame3Dimensional | None = None
    ) -> Vector3Dimensional:
        """
        :return: The unit vector against the y-axis of ``reference_frame``.
        """
        return cls(x=0, y=-1, z=0, reference_frame=reference_frame)

    @classmethod
    def NEGATIVE_Z(
        cls, *, reference_frame: CartesianFrame3Dimensional | None = None
    ) -> Vector3Dimensional:
        """
        :return: The unit vector against the z-axis of ``reference_frame``.
        """
        return cls(x=0, y=0, z=-1, reference_frame=reference_frame)

    @classmethod
    def unit_vector(
        cls,
        *,
        x: sm.ScalarData = 0,
        y: sm.ScalarData = 0,
        z: sm.ScalarData = 0,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ) -> Vector3Dimensional:
        """
        :return: The vector of the given coordinates scaled to length one, assuming it is
            not the zero vector.
        """
        v = cls(x=x, y=y, z=z, reference_frame=reference_frame)
        v.scale(a=1, unsafe=True)
        return v

    @classmethod
    def create_with_variables(
        cls,
        *,
        name: str,
        resolver: Callable[[], list[float] | np.ndarray] | None = None,
    ) -> Self:
        """
        Creates a Vector3Dimensional object with float variables in all relevant entries.

        :param name: Name for the variables.
        :param resolver: Callable that returns the actual vector when called.
        :return: Vector3Dimensional object with float variables.
        """
        x = sm.FloatVariable(name=f"{name}.x")
        y = sm.FloatVariable(name=f"{name}.y")
        z = sm.FloatVariable(name=f"{name}.z")
        result = cls(
            x=x,
            y=y,
            z=z,
            reference_frame=None,
        )
        if resolver is not None:
            x.resolve = lambda: resolver()[0]
            y.resolve = lambda: resolver()[1]
            z.resolve = lambda: resolver()[2]
        return result

    @property
    def x(self) -> sm.Scalar:
        """
        The x-coordinate of the vector.
        """
        return self[0]

    @x.setter
    def x(self, value: sm.ScalarData) -> None:
        """
        Sets the x-coordinate of the vector.
        """
        self[0] = value

    @property
    def y(self) -> sm.Scalar:
        """
        The y-coordinate of the vector.
        """
        return self[1]

    @y.setter
    def y(self, value: sm.ScalarData) -> None:
        """
        Sets the y-coordinate of the vector.
        """
        self[1] = value

    @property
    def z(self) -> sm.Scalar:
        return self[2]

    @z.setter
    def z(self, value: sm.ScalarData):
        self[2] = value

    def __add__(self, other: Vector3Dimensional) -> Vector3Dimensional:
        """
        :raises ReferenceFrameMismatchError: If ``other`` is given in another frame.
        """
        if isinstance(other, Vector3Dimensional):
            self.ensure_same_reference_frame(
                other=other, context="the added Vector3Dimensional"
            )
            result = Vector3Dimensional.from_casadi_sx(
                casadi_sx=ca.SX.binary(ca.OP_ADD, self.casadi_sx, other.casadi_sx)
            )
        else:
            return NotImplemented
        result.reference_frame = self.reference_frame
        return result

    def __sub__(self, other: Vector3Dimensional) -> Vector3Dimensional:
        """
        :raises ReferenceFrameMismatchError: If ``other`` is given in another frame.
        """
        if isinstance(other, Vector3Dimensional):
            self.ensure_same_reference_frame(
                other=other, context="the subtracted Vector3Dimensional"
            )
            result = Vector3Dimensional.from_casadi_sx(
                casadi_sx=ca.SX.binary(ca.OP_SUB, self.casadi_sx, other.casadi_sx)
            )
        else:
            return NotImplemented
        result.reference_frame = self.reference_frame
        return result

    def __mul__(self, other: sm.ScalarData) -> Vector3Dimensional:
        """
        :return: The vector scaled by ``other``, in the same frame.
        """
        if isinstance(other, sm.ScalarData):
            result = Vector3Dimensional.from_casadi_sx(
                casadi_sx=ca.SX.binary(ca.OP_MUL, self.casadi_sx, sm.to_sx(other))
            )
        else:
            return NotImplemented
        result.reference_frame = self.reference_frame
        return result

    def __rmul__(self, other: float) -> Vector3Dimensional:
        """
        :return: The vector scaled by ``other``, in the same frame.
        """
        if isinstance(other, (int, float)):
            result = Vector3Dimensional.from_casadi_sx(
                casadi_sx=ca.SX.binary(ca.OP_MUL, self.casadi_sx, sm.to_sx(other))
            )
        else:
            return NotImplemented
        result.reference_frame = self.reference_frame
        return result

    def __truediv__(self, other: sm.ScalarData) -> Vector3Dimensional:
        """
        :return: The vector divided by ``other``, in the same frame.
        """
        if isinstance(other, sm.ScalarData):
            result = Vector3Dimensional.from_casadi_sx(
                casadi_sx=ca.SX.binary(ca.OP_DIV, self.casadi_sx, sm.to_sx(other))
            )
        else:
            return NotImplemented
        result.reference_frame = self.reference_frame
        return result

    def safe_division(
        self,
        *,
        other: sm.ScalarData,
        if_nan: Vector3Dimensional | None = None,
    ) -> sm.GenericSymbolicType:
        """
        A division in which no sub-expression is NaN, as a NaN in a branch of an if-else
        that is not returned would still make the whole expression NaN.
        """
        if if_nan is None:
            if_nan = Vector3Dimensional()
        save_denominator = sm.if_eq_zero(
            condition=other, if_result=sm.Scalar(1), else_result=other
        )
        return sm.if_eq_zero(
            other, if_result=if_nan, else_result=self / save_denominator
        )

    def __neg__(self) -> Vector3Dimensional:
        """
        :return: The vector pointing the opposite way, in the same frame.
        """
        result = Vector3Dimensional.from_casadi_sx(
            casadi_sx=ca.SX.unary(ca.OP_NEG, self.casadi_sx)
        )
        result.reference_frame = self.reference_frame
        return result

    def __matmul__(self, other: Vector3Dimensional) -> sm.Scalar:
        """
        :return: The dot product of this vector and ``other``, as :meth:`dot` computes it.
        """
        return self.dot(other=other)

    def cross(self, *, other: Vector3Dimensional) -> Vector3Dimensional:
        """
        :param other: A vector given in the same frame.
        :return: The vector perpendicular to both, as long as the area of the
            parallelogram they span, such that this vector, ``other`` and the result
            are right-handed, as the frame is.
        :raises ReferenceFrameMismatchError: If both vectors are given in a frame and the
            frames differ.
        """
        self.ensure_same_coordinate_system(other=other, context="the crossed vector")
        result = ca.cross(self.casadi_sx[:3], other.casadi_sx[:3])
        result = self.__class__.from_iterable(data=result)
        result.reference_frame = self.reference_frame
        return result

    def scale(self, *, a: sm.ScalarData, unsafe: bool = False) -> None:
        """
        Scales the vector in place to length ``a``.

        :param a: The length the vector gets.
        :param unsafe: Whether to divide by the norm without guarding against the zero vector.
        """
        if unsafe:
            self.casadi_sx = ((self / self.norm()) * a).casadi_sx
        else:
            self.casadi_sx = (self.safe_division(other=self.norm()) * a).casadi_sx

    def project_to_cone(
        self,
        *,
        frame_V_cone_axis: Vector3Dimensional,
        cone_theta: sm.ScalarData,
    ) -> Vector3Dimensional:
        """
        Projects a vector onto the boundary of a cone, handling a vector collinear with the
        cone's axis.

        :param frame_V_cone_axis: The axis of the cone.
        :param cone_theta: The half-angle of the cone in radians.
        :return: The projection of this vector onto the cone's boundary.
        """
        frame_V_current = self
        frame_V_cone_axis_normed = copy(frame_V_cone_axis)
        frame_V_cone_axis_normed.scale(a=1)
        beta = frame_V_current @ frame_V_cone_axis_normed
        norm_v = frame_V_current.norm()

        # Compute the perpendicular component.
        v_perp = frame_V_current - (frame_V_cone_axis_normed * beta)
        norm_v_perp = v_perp.norm()
        v_perp.scale(a=1)

        s = beta * sm.cos(cone_theta) + norm_v_perp * sm.sin(cone_theta)
        projected_vector = (
            (frame_V_cone_axis_normed * sm.cos(cone_theta))
            + (v_perp * sm.sin(cone_theta))
        ) * s
        # Handle the case when v is collinear with a.
        project_on_cone_boundary = sm.if_less(
            a=norm_v_perp,
            b=1e-8,
            if_result=frame_V_cone_axis_normed * norm_v * sm.cos(cone_theta),
            else_result=projected_vector,
        )

        return sm.if_greater_eq(
            a=beta,
            b=norm_v * np.cos(cone_theta),
            if_result=frame_V_current,
            else_result=project_on_cone_boundary,
        )

    def angle_between(self, *, other: Vector3Dimensional) -> sm.Scalar:
        """
        :return: The angle between this vector and ``other``, in radians from 0 to pi.
        """
        return sm.acos(
            sm.limit(
                self @ other / (self.norm() * other.norm()),
                lower_limit=-1,
                upper_limit=1,
            )
        )

    def slerp(
        self, *, other: Vector3Dimensional, t: sm.ScalarData
    ) -> Vector3Dimensional:
        """
        spherical linear interpolation
        :param other: vector of same length as self
        :param t: value between 0 and 1. 0 is v1 and 1 is v2
        """
        angle = sm.safe_acos(self @ other)
        angle2 = sm.if_eq(angle, 0, sm.Scalar(data=1), angle)
        return sm.if_eq(
            angle,
            0,
            self,
            self * (sm.sin((1 - t) * angle2) / sm.sin(angle2))
            + other * (sm.sin(t * angle2) / sm.sin(angle2)),
        )

    @property
    def point_3_dimensional(self) -> Point3Dimensional:
        """
        :return: The point this vector reaches from the origin of the reference frame.
        """
        result = Point3Dimensional.from_casadi_sx(casadi_sx=copy(self.casadi_sx))
        result.reference_frame = self.reference_frame
        return result


@dataclass(eq=False, init=False, repr=False, kw_only=True)
class Point3Dimensional(
    SymbolicSpatialValue,
    Point[Vector3Dimensional],
):
    """
    A point in 3D space, given in a reference frame.

    .. note:: It is stored as a 4d vector whose last entry is always a 1.
    """

    def __init__(
        self,
        x: sm.ScalarData = 0,
        y: sm.ScalarData = 0,
        z: sm.ScalarData = 0,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ) -> None:
        """

        :param x: X-coordinate of the point. Defaults to 0.
        :param y: Y-coordinate of the point. Defaults to 0.
        :param z: Z-coordinate of the point. Defaults to 0.
        :param reference_frame:
        """
        self.casadi_sx = sm.to_sx([x, y, z, 1])
        self.reference_frame = reference_frame
        super().__post_init__()

    def _verify_type(self) -> None:
        if self.shape == (3, 1):
            casadi_sx = ca.SX.zeros(4)
            casadi_sx[:3, 0] = self._casadi_sx
            self._casadi_sx = casadi_sx
        elif self.shape != (4, 1):
            raise WrongDimensionsError(
                expected_dimensions=(4, 1), actual_dimensions=self.shape
            )
        self._casadi_sx[3, 0] = 1

    @classmethod
    def from_iterable(
        cls,
        *,
        data: sm.VectorData,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ) -> Point3Dimensional:
        """
        Creates a :class:`Point3Dimensional` from 1D array-like data.

        :param data: The array-like data, such as a list, tuple or numpy array.
        :param reference_frame: The frame the result is given in. Taken from `data` if it
            has one and this is not given.
        :return: The :class:`Point3Dimensional` holding `data`.
        """
        if isinstance(data, SymbolicSpatialType) and reference_frame is None:
            reference_frame = data.reference_frame
        result = cls.from_casadi_sx(casadi_sx=copy(sm.to_sx(data)))
        result.reference_frame = reference_frame
        return result

    @classmethod
    def _from_constant_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        reference_frame = cls._parse_optional_frame_from_json(
            data=data, frame=SpatialFrameKey.REFERENCE, **kwargs
        )
        return cls.from_iterable(
            data=data["data"][:3],
            reference_frame=reference_frame,
        )

    @classmethod
    def create_with_variables(
        cls,
        *,
        name: str,
        resolver: Callable[[], list[float] | np.ndarray] | None = None,
    ) -> Self:
        """
        Creates a Vector3Dimensional object with float variables in all relevant entries.

        :param name: Name for the variables.
        :param resolver: Callable that returns the actual vector when called.
        :return: Vector3Dimensional object with float variables.
        """
        x = sm.FloatVariable(name=f"{name}.x")
        y = sm.FloatVariable(name=f"{name}.y")
        z = sm.FloatVariable(name=f"{name}.z")
        result = cls(
            x=x,
            y=y,
            z=z,
            reference_frame=None,
        )
        if resolver is not None:
            x.resolve = lambda: resolver()[0]
            y.resolve = lambda: resolver()[1]
            z.resolve = lambda: resolver()[2]
        return result

    def norm(self) -> sm.Scalar:
        """
        :return: The distance of the point from the origin of its frame.
        """
        return sm.Scalar.from_casadi_sx(casadi_sx=ca.norm_2(self[:3].casadi_sx))

    @property
    def x(self) -> sm.Scalar:
        """
        The x-coordinate of the point.
        """
        return self[0]

    @x.setter
    def x(self, value: sm.ScalarData) -> None:
        """
        Sets the x-coordinate of the point.
        """
        self[0] = value

    @property
    def y(self) -> sm.Scalar:
        """
        The y-coordinate of the point.
        """
        return self[1]

    @y.setter
    def y(self, value: sm.ScalarData) -> None:
        """
        Sets the y-coordinate of the point.
        """
        self[1] = value

    @property
    def z(self) -> sm.Scalar:
        """
        The z-coordinate of the point.
        """
        return self[2]

    @z.setter
    def z(self, value: sm.ScalarData) -> None:
        """
        Sets the z-coordinate of the point.
        """
        self[2] = value

    def __add__(self, other: Vector3Dimensional) -> Point3Dimensional:
        """
        :raises ReferenceFrameMismatchError: If ``other`` is given in another frame.
        """
        if isinstance(other, Vector3Dimensional):
            self.ensure_same_reference_frame(
                other=other, context="the added Vector3Dimensional"
            )
            result = Point3Dimensional.from_casadi_sx(
                casadi_sx=ca.SX.binary(ca.OP_ADD, self.casadi_sx, other.casadi_sx)
            )
        else:
            return NotImplemented
        result.reference_frame = self.reference_frame
        return result

    @overload
    def __sub__(self, other: Point3Dimensional) -> Vector3Dimensional:
        """
        :return: The vector from ``other`` to this point.
        """

    @overload
    def __sub__(self, other: Vector3Dimensional) -> Point3Dimensional:
        """
        :return: This point moved back by ``other``.
        """

    def __sub__(self, other):
        """
        :raises ReferenceFrameMismatchError: If ``other`` is given in another frame.
        """
        if isinstance(other, Point3Dimensional):
            self.ensure_same_reference_frame(
                other=other, context="the subtracted Point3Dimensional"
            )
            result = Vector3Dimensional.from_casadi_sx(
                casadi_sx=ca.SX.binary(ca.OP_SUB, self.casadi_sx, other.casadi_sx)
            )
        elif isinstance(other, Vector3Dimensional):
            self.ensure_same_reference_frame(
                other=other, context="the subtracted Vector3Dimensional"
            )
            result = Point3Dimensional.from_casadi_sx(
                casadi_sx=ca.SX.binary(ca.OP_SUB, self.casadi_sx, other.casadi_sx)
            )
        else:
            return NotImplemented
        result.reference_frame = self.reference_frame
        return result

    def __neg__(self) -> Point3Dimensional:
        """
        :return: The point mirrored through the origin of its frame, in the same frame.
        """
        result = Point3Dimensional.from_casadi_sx(
            casadi_sx=ca.SX.unary(ca.OP_NEG, self.casadi_sx)
        )
        result.reference_frame = self.reference_frame
        return result

    def project_to_plane(
        self,
        *,
        frame_V_plane_vector1: Vector3Dimensional,
        frame_V_plane_vector2: Vector3Dimensional,
    ) -> tuple[Point3Dimensional, sm.Scalar]:
        """
        Projects a point onto a plane defined by two vectors.

        This function assumes that all parameters are defined with respect to the same
        reference frame.

        :param frame_V_plane_vector1: First vector defining the plane
        :param frame_V_plane_vector2: Second vector defining the plane
        :return: Tuple of (projected point on the plane, signed distance from point to
            plane)
        """
        normal = frame_V_plane_vector1.cross(other=frame_V_plane_vector2)
        normal.scale(a=1)
        frame_V_current = self.vector3
        d = normal @ frame_V_current
        v: Vector3Dimensional = normal * d
        projection = self - v
        return projection, d

    def project_to_line(
        self, *, line_point: Point3Dimensional, line_direction: Vector3Dimensional
    ) -> tuple[Point3Dimensional, sm.Scalar]:
        """
        :param line_point: a point that the line intersects, must have the same reference frame as self
        :param line_direction: the direction of the line, must have the same reference frame as self
        :return: tuple of (closest point on the line, shortest distance between self and the line)
        """
        lp_vector = self - line_point
        cross_product = lp_vector.cross(other=line_direction)
        distance = cross_product.norm() / line_direction.norm()

        line_direction_unit = line_direction / line_direction.norm()
        projection_length = lp_vector @ line_direction_unit
        closest_point = line_point + line_direction_unit * projection_length

        return closest_point, distance

    def distance_to_line_segment(
        self,
        *,
        line_start: Point3Dimensional,
        line_end: Point3Dimensional,
    ) -> tuple[sm.Scalar, Point3Dimensional]:
        """
        All parameters must have the same reference frame as self.

        :param line_start: start of the approached line
        :param line_end: end of the approached line
        :return: distance to line, the nearest point on the line
        """
        frame_P_current = self
        frame_P_line_start = line_start
        frame_P_line_end = line_end
        frame_V_line_vec = frame_P_line_end - frame_P_line_start
        pnt_vec = frame_P_current - frame_P_line_start
        line_len = frame_V_line_vec.norm()
        line_unitvec = frame_V_line_vec / line_len
        pnt_vec_scaled = pnt_vec / line_len
        t = line_unitvec @ pnt_vec_scaled
        t = sm.limit(t, lower_limit=0.0, upper_limit=1.0)
        frame_V_offset = frame_V_line_vec * t
        dist = (frame_V_offset - pnt_vec).norm()
        frame_P_nearest = frame_P_line_start + frame_V_offset
        return dist, frame_P_nearest

    def midpoint(self, *, other: Point3Dimensional) -> Point3Dimensional:
        """
        :param other: The point to meet halfway.
        :return: The point midway between this one and ``other``.
        """
        return self + (other - self) / 2

    @property
    def vector3(self) -> Vector3Dimensional:
        """
        :return: The vector from the origin of the reference frame to this point.
        """
        result = Vector3Dimensional.from_casadi_sx(casadi_sx=copy(self.casadi_sx))
        result.reference_frame = self.reference_frame
        return result

    @property
    def generic_vector(self) -> sm.Vector:
        """
        :return: The coordinates of this point as a vector without spatial semantics.
        """
        return sm.Vector.from_casadi_sx(casadi_sx=copy(self.casadi_sx[:3]))


@dataclass(eq=False, kw_only=True)
class Line3Dimensional(Line[Point3Dimensional]):
    """
    An infinite straight line in 3D space.
    """

    point: Point3Dimensional
    """
    A point the line passes through.
    """

    direction: Vector3Dimensional
    """
    The direction the line runs in, in the same reference frame as :attr:`point`.
    """


@dataclass(eq=False, kw_only=True)
class LineSegment3Dimensional(LineSegment[Line3Dimensional]):
    """
    The part of a straight line in 3D space between two points.
    """

    start: Point3Dimensional
    """
    The point the segment runs from.
    """

    end: Point3Dimensional
    """
    The point the segment runs to, in the same reference frame as :attr:`start`.
    """

    @property
    def direction(self) -> Vector3Dimensional:
        """
        :return: The unit vector from :attr:`start` towards :attr:`end`.
        """
        direction = self.end - self.start
        direction.scale(a=1)
        return direction


@dataclass(eq=False, init=False, repr=False, kw_only=True)
class Quaternion(
    SymbolicSpatialValue[HomogeneousTransformationMatrix3Dimensional],
    Orientation,
):
    """
    Represents a quaternion, which is a mathematical entity used to encode rotations in
    three-dimensional space.

    The Quaternion class provides methods for creating quaternion objects from various
    representations, such as axis-angle, roll-pitch-yaw, and rotation matrices. It
    supports operations to define and manipulate rotations in 3D space efficiently.
    Quaternions are used extensively in physics, computer graphics, robotics, and
    aerospace engineering to represent orientations and rotations.
    """

    def __init__(
        self,
        x: sm.ScalarData = 0,
        y: sm.ScalarData = 0,
        z: sm.ScalarData = 0,
        w: sm.ScalarData = 1,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ):
        """

        :param x: X-coordinate of the point. Defaults to 0.
        :param y: Y-coordinate of the point. Defaults to 0.
        :param z: Z-coordinate of the point. Defaults to 0.
        :param w: Z-coordinate of the point. Defaults to 1.
        :param reference_frame:
        It will be visualized at the origin of the vis_frame
        """
        self.casadi_sx = sm.to_sx([x, y, z, w])
        self.reference_frame = reference_frame
        super().__post_init__()
        if self.is_constant():
            self.normalize()

    def _verify_type(self):
        if self.shape != (4, 1):
            raise WrongDimensionsError(
                expected_dimensions=(4, 1), actual_dimensions=self.shape
            )

    def __neg__(self) -> Quaternion:
        """
        :return: The quaternion of opposite sign, which encodes the same rotation.
        """
        return Quaternion.from_iterable(data=self.casadi_sx.__neg__())

    @classmethod
    def _from_constant_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        reference_frame = cls._parse_optional_frame_from_json(
            data=data, frame=SpatialFrameKey.REFERENCE, **kwargs
        )
        return cls.from_iterable(
            data=data["data"],
            reference_frame=reference_frame,
        )

    @classmethod
    def from_iterable(
        cls,
        *,
        data: sm.VectorData,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ) -> Quaternion:
        """
        Creates a :class:`Quaternion` from 1D array-like data.

        :param data: The array-like data, such as a list, tuple or numpy array.
        :param reference_frame: The frame the result is given in. Taken from `data` if it
            has one and this is not given.
        :return: The :class:`Quaternion` holding `data`.
        """
        if hasattr(data, "shape") and len(data.shape) > 1 and data.shape[1] != 1:
            raise ValueError("The iterable must be a 1d list, tuple or array")
        return cls(
            x=data[0],
            y=data[1],
            z=data[2],
            w=data[3],
            reference_frame=reference_frame,
        )

    @property
    def x(self) -> sm.Scalar:
        return self[0]

    @x.setter
    def x(self, value: sm.ScalarData):
        self[0] = value

    @property
    def y(self) -> sm.Scalar:
        return self[1]

    @y.setter
    def y(self, value: sm.ScalarData):
        self[1] = value

    @property
    def z(self) -> sm.Scalar:
        return self[2]

    @z.setter
    def z(self, value: sm.ScalarData):
        self[2] = value

    @property
    def w(self) -> sm.Scalar:
        return self[3]

    @w.setter
    def w(self, value: sm.ScalarData):
        self[3] = value

    @classmethod
    def from_axis_angle(cls, *, axis_angle: AxisAngle) -> Quaternion:
        """
        Creates a quaternion from an axis-angle representation.

        :param axis_angle: The rotation to convert.
        :return: A quaternion representing the rotation defined by the given axis and
            angle, expressed in the frame of the axis angle.
        """
        axis = axis_angle.axis
        half_angle = axis_angle.angle / 2
        return cls(
            x=axis[0] * sm.sin(half_angle),
            y=axis[1] * sm.sin(half_angle),
            z=axis[2] * sm.sin(half_angle),
            w=sm.cos(half_angle),
            reference_frame=axis_angle.reference_frame,
        )

    @classmethod
    def from_rpy(
        cls,
        *,
        roll: sm.ScalarData,
        pitch: sm.ScalarData,
        yaw: sm.ScalarData,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ) -> Quaternion:
        """
        Creates a Quaternion instance from specified roll, pitch, and yaw angles.

        The method computes the quaternion representation of the given roll, pitch, and
        yaw angles using trigonometric transformations based on their half-angle values
        for efficient calculations.

        :param roll: The roll angle in radians.
        :param pitch: The pitch angle in radians.
        :param yaw: The yaw angle in radians.
        :param reference_frame: Optional reference frame entity associated with the
            quaternion.
        :return: A Quaternion instance representing the rotation defined by the
            specified roll, pitch, and yaw angles.
        """
        roll = sm.to_sx(roll)
        pitch = sm.to_sx(pitch)
        yaw = sm.to_sx(yaw)
        roll_half = sm.to_sx(roll / 2.0)
        pitch_half = sm.to_sx(pitch / 2.0)
        yaw_half = sm.to_sx(yaw / 2.0)

        c_roll = ca.cos(roll_half)
        s_roll = ca.sin(roll_half)
        c_pitch = ca.cos(pitch_half)
        s_pitch = ca.sin(pitch_half)
        c_yaw = ca.cos(yaw_half)
        s_yaw = ca.sin(yaw_half)

        cc = c_roll * c_yaw
        cs = c_roll * s_yaw
        sc = s_roll * c_yaw
        ss = s_roll * s_yaw

        x = c_pitch * sc - s_pitch * cs
        y = c_pitch * ss + s_pitch * cc
        z = c_pitch * cs - s_pitch * sc
        w = c_pitch * cc + s_pitch * ss

        return cls(x=x, y=y, z=z, w=w, reference_frame=reference_frame)

    @classmethod
    def from_rotation_matrix(
        cls,
        *,
        rotation_matrix: RotationMatrix | HomogeneousTransformationMatrix3Dimensional,
    ) -> Quaternion:
        """
        :param rotation_matrix: The rotation to describe, of which a transformation
            matrix contributes only its rotation.
        :return: The quaternion describing the same rotation.
        """
        if rotation_matrix.is_constant():
            quaternion = (
                _compiled_rotation_matrix_to_quaternion()(rotation_matrix.to_np())
                .full()
                .ravel()
            )
        else:
            quaternion = rotation_matrix_to_quaternion(rotation_matrix.generic_matrix)
        return cls.from_iterable(
            data=quaternion, reference_frame=rotation_matrix.reference_frame
        )

    def conjugate(self) -> Quaternion:
        return Quaternion(
            x=-self[0],
            y=-self[1],
            z=-self[2],
            w=self[3],
            reference_frame=self.reference_frame,
        )

    def to_coordinate_change(self) -> HomogeneousTransformationMatrix3Dimensional:
        return RotationMatrix.from_quaternion(quaternion=self).to_coordinate_change()

    @classmethod
    def from_coordinate_change(
        cls, *, change: HomogeneousTransformationMatrix3Dimensional
    ) -> Quaternion:
        return cls.from_rotation_matrix(rotation_matrix=change.rotation_matrix)

    def multiply(self, *, q: Quaternion) -> Quaternion:
        """
        Hamilton product of this quaternion with *q*.
        """
        return Quaternion(
            x=self.x * q.w + self.y * q.z - self.z * q.y + self.w * q.x,
            y=-self.x * q.z + self.y * q.w + self.z * q.x + self.w * q.y,
            z=self.x * q.y - self.y * q.x + self.z * q.w + self.w * q.z,
            w=-self.x * q.x - self.y * q.y - self.z * q.z + self.w * q.w,
            reference_frame=self.reference_frame,
        )

    def diff(self, *, q: Quaternion) -> Quaternion:
        """
        :return: quaternion p, such that self*p=q
        """
        return self.conjugate().multiply(q=q)

    def _normalize_numerically(self) -> None:
        """
        Normalize this quaternion in-place using numpy arithmetic.

        Called by :meth:`normalize` when the quaternion is constant.  Using numpy avoids
        constructing symbolic CasADi expressions, which is substantially faster for
        values loaded from a database.
        """
        values = self.to_np().ravel()
        self._casadi_sx = ca.SX(ca.DM(values / np.linalg.norm(values)))

    def normalize(self) -> None:
        if self._casadi_sx.is_constant():
            self._normalize_numerically()
            return
        norm_ = self.generic_vector.norm()
        self.x /= norm_
        self.y /= norm_
        self.z /= norm_
        self.w /= norm_

    @property
    def axis_angle(self) -> AxisAngle:
        """
        :return: The rotation this quaternion describes.
        """
        return AxisAngle.from_quaternion(quaternion=self)

    @property
    def generic_vector(self) -> sm.Vector:
        """
        :return: This quaternion as a vector without spatial semantics.
        """
        return sm.Vector.from_casadi_sx(casadi_sx=copy(self.casadi_sx))

    @property
    def rpy(self) -> tuple[sm.Scalar, sm.Scalar, sm.Scalar]:
        """
        :return: roll, pitch, yaw
        """
        return self.to_coordinate_change().rpy

    def dot(self, *, other: Quaternion) -> sm.Scalar:
        """
        Inner product of this quaternion with *other*; not implemented for other types.
        """
        if isinstance(other, Quaternion):
            return sm.Scalar(ca.mtimes(self.casadi_sx.T, other.casadi_sx))
        return NotImplemented

    def rotational_distance(self, *, other: Quaternion) -> sm.Scalar:
        """
        Calculate the rotational error between two orientations.

        The dot product is taken as an absolute value, so the two quaternions that
        describe every rotation count as the same orientation.

        :param other: The second orientation.
        :return: The angle between the two orientations, 0 when they describe the same
            rotation.
        """
        return 2 * sm.safe_acos(abs(self.dot(other=other)))

    def slerp(self, *, other: Quaternion, t: sm.ScalarData) -> Quaternion:
        """
        Spherical linear interpolation that takes into account that q == -q t=0 will
        return self and t=1 will return other.

        :param other: the other quaternion
        :param t: float, 0-1
        :return: 4x1 Matrix; Return spherical linear interpolation between two
            quaternions.
        """
        cos_half_theta = self.dot(other=other)

        if0 = -cos_half_theta
        other = sm.if_greater_zero(if0, -other, other)
        cos_half_theta = sm.if_greater_zero(if0, -cos_half_theta, cos_half_theta)

        if1 = abs(cos_half_theta) - 1.0

        # enforce acos(x) with -1 < x < 1
        cos_half_theta = min(sm.Scalar(1), cos_half_theta)
        cos_half_theta = max(sm.Scalar(-1), cos_half_theta)

        half_theta = sm.acos(cos_half_theta)

        sin_half_theta = sm.sqrt(1.0 - cos_half_theta * cos_half_theta)
        if2 = 0.001 - abs(sin_half_theta)

        ratio_a = (sm.sin((1.0 - t) * half_theta)).safe_division(other=sin_half_theta)
        ratio_b = sm.sin(t * half_theta).safe_division(other=sin_half_theta)

        mid_quaternion = Quaternion.from_iterable(
            data=self.generic_vector * 0.5 + other.generic_vector * 0.5
        )
        slerped_quaternion = Quaternion.from_iterable(
            data=self.generic_vector * ratio_a + other.generic_vector * ratio_b
        )

        return sm.if_greater_eq_zero(
            if1, self, sm.if_greater_zero(if2, mid_quaternion, slerped_quaternion)
        )


@dataclass(eq=False, init=False, repr=False, kw_only=True)
class AxisAngle(
    SymbolicSpatialValue[HomogeneousTransformationMatrix3Dimensional],
    Orientation,
):
    """
    A rotation by an angle around a unit axis.
    """

    def __init__(
        self,
        axis: Vector3Dimensional | None = None,
        angle: sm.ScalarData = 0,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ):
        """
        :param axis: The unit axis to rotate around. Defaults to the z-axis.
        :param angle: The angle to rotate by, in radians.
        :param reference_frame: The frame the axis is expressed in.
        """
        if axis is None:
            axis = Vector3Dimensional.Z()
        self.casadi_sx = sm.to_sx([axis.x, axis.y, axis.z, angle])
        self.reference_frame = reference_frame
        super().__post_init__()

    def _verify_type(self):
        if self.shape != (4, 1):
            raise WrongDimensionsError(
                expected_dimensions=(4, 1), actual_dimensions=self.shape
            )

    @classmethod
    def _from_constant_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        reference_frame = cls._parse_optional_frame_from_json(
            data=data, frame=SpatialFrameKey.REFERENCE, **kwargs
        )
        return cls(
            axis=Vector3Dimensional(*data["axis"]),
            angle=data["angle"],
            reference_frame=reference_frame,
        )

    def _constant_to_json(self) -> dict[str, Any]:
        return {
            "axis": self.axis.to_np()[:3].tolist(),
            "angle": float(self.angle),
        }

    @classmethod
    def from_quaternion(cls, *, quaternion: Quaternion) -> AxisAngle:
        """
        The identity rotation has no axis of its own and is read as a rotation by zero
        around the z-axis.

        :param quaternion: The rotation to describe, normalized in place.
        :return: The rotation the quaternion describes, with an angle in [0, 2 pi].
        """
        quaternion.normalize()
        sine_of_half_angle = sm.sqrt(1 - quaternion.w**2)
        divisor = sm.if_eq_zero(sine_of_half_angle, sm.Scalar(1), sine_of_half_angle)
        angle = sm.if_eq_zero(
            sine_of_half_angle,
            sm.Scalar(0),
            sm.Scalar(2 * sm.acos(sm.limit(quaternion.w, -1, 1))),
        )
        x = sm.if_eq_zero(sine_of_half_angle, sm.Scalar(0), quaternion.x / divisor)
        y = sm.if_eq_zero(sine_of_half_angle, sm.Scalar(0), quaternion.y / divisor)
        z = sm.if_eq_zero(sine_of_half_angle, sm.Scalar(1), quaternion.z / divisor)
        return cls(
            axis=Vector3Dimensional(x=x, y=y, z=z),
            angle=angle,
            reference_frame=quaternion.reference_frame,
        )

    @classmethod
    def from_rotation_matrix(cls, *, rotation_matrix: RotationMatrix) -> AxisAngle:
        """
        The identity rotation has no axis of its own and is read as a rotation by zero
        around the z-axis.

        :param rotation_matrix: The rotation to describe.
        :return: The rotation the matrix describes, with an angle in [0, pi].
        """
        rotation = rotation_matrix.generic_matrix[:3, :3]
        cosine = (rotation.trace() - 1) / 2
        # the guards keep the derivative finite where acos has none
        angle = sm.if_greater_eq(
            cosine,
            1,
            sm.Scalar(0),
            sm.if_less_eq(cosine, -1, sm.Scalar(np.pi), sm.acos(cosine)),
        )

        # 2 sin(angle) times the axis, which vanishes at half a turn
        scaled_axis = Vector3Dimensional(
            x=rotation[2, 1] - rotation[1, 2],
            y=rotation[0, 2] - rotation[2, 0],
            z=rotation[1, 0] - rotation[0, 1],
        )
        scaled_axis_length = scaled_axis.norm()
        axis_within_quarter_turn = sm.if_eq_zero(
            scaled_axis_length,
            Vector3Dimensional.Z(),
            scaled_axis / sm.if_eq_zero(scaled_axis_length, 1, scaled_axis_length),
        )

        # (1 - cos(angle)) times the axis times its transpose, which vanishes at no
        # turn; its column with the largest diagonal entry is the axis up to its sign
        axis_outer_product = (rotation + rotation.T) / 2 - sm.Matrix.eye(
            size=3
        ) * cosine
        columns = [
            Vector3Dimensional(*(axis_outer_product[row, column] for row in range(3)))
            for column in range(3)
        ]
        largest_column = sm.if_greater(
            rotation[2, 2],
            sm.max(rotation[0, 0], rotation[1, 1]),
            columns[2],
            sm.if_greater(rotation[1, 1], rotation[0, 0], columns[1], columns[0]),
        )
        axis_up_to_sign = largest_column / largest_column.norm()
        axis_beyond_quarter_turn = sm.if_less(
            axis_up_to_sign @ scaled_axis, 0, -axis_up_to_sign, axis_up_to_sign
        )

        axis = sm.if_greater_zero(
            cosine, axis_within_quarter_turn, axis_beyond_quarter_turn
        )
        return cls(
            axis=axis, angle=angle, reference_frame=rotation_matrix.reference_frame
        )

    @property
    def axis(self) -> Vector3Dimensional:
        """
        :return: The unit axis this rotation turns around.
        """
        return Vector3Dimensional(
            x=self[0], y=self[1], z=self[2], reference_frame=self.reference_frame
        )

    @property
    def angle(self) -> sm.Scalar:
        """
        :return: The angle this rotation turns by, in radians.
        """
        return self[3]

    @property
    def quaternion(self) -> Quaternion:
        """
        :return: The rotation this axis angle describes.
        """
        return Quaternion.from_axis_angle(axis_angle=self)

    def to_coordinate_change(self) -> HomogeneousTransformationMatrix3Dimensional:
        return RotationMatrix.from_axis_angle(axis_angle=self).to_coordinate_change()

    @classmethod
    def from_coordinate_change(
        cls, *, change: HomogeneousTransformationMatrix3Dimensional
    ) -> AxisAngle:
        return cls.from_rotation_matrix(rotation_matrix=change.rotation_matrix)


@dataclass(eq=False, init=False, repr=False, kw_only=True)
class VectorPair(
    SymbolicSpatialValue[HomogeneousTransformationMatrix3Dimensional],
    ABC,
):
    """
    Six numbers made of two vectors given along the axes of the same reference frame:
    a rotational part in the upper three entries and a translational part in the lower
    three, such as the angular and the linear velocity of a :class:`Twist`.
    """

    def __init__(
        self,
        *,
        rotational_part: Vector3Dimensional | None,
        translational_part: Vector3Dimensional | None,
        reference_frame: CartesianFrame3Dimensional | None,
    ) -> None:
        """
        :param rotational_part: How the body turns, in the upper three entries; zero if
            None.
        :param translational_part: How a point of the body moves, in the lower three
            entries; zero if None.
        :param reference_frame: The frame along whose axes both vectors are given.
        """
        if rotational_part is None:
            rotational_part = Vector3Dimensional()
        if translational_part is None:
            translational_part = Vector3Dimensional()
        self.casadi_sx = sm.to_sx(
            [
                rotational_part.x,
                rotational_part.y,
                rotational_part.z,
                translational_part.x,
                translational_part.y,
                translational_part.z,
            ]
        )
        self.reference_frame = reference_frame
        super().__post_init__()

    @classproperty
    @abstractmethod
    def _rotational_part_name(cls) -> str:
        """
        :return: The name of the rotational part, which is both its keyword in the
            constructor and its key in the json.
        """

    @classproperty
    @abstractmethod
    def _translational_part_name(cls) -> str:
        """
        :return: The name of the translational part, which is both its keyword in the
            constructor and its key in the json.
        """

    def _verify_type(self) -> None:
        if self.shape != (6, 1):
            raise WrongDimensionsError(
                expected_dimensions=(6, 1), actual_dimensions=self.shape
            )

    @classmethod
    def _from_constant_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        reference_frame = cls._parse_optional_frame_from_json(
            data=data, frame=SpatialFrameKey.REFERENCE, **kwargs
        )
        return cls(
            **{
                cls._rotational_part_name: Vector3Dimensional(
                    *data[cls._rotational_part_name]
                ),
                cls._translational_part_name: Vector3Dimensional(
                    *data[cls._translational_part_name]
                ),
            },
            reference_frame=reference_frame,
        )

    def _constant_to_json(self) -> dict[str, Any]:
        """
        Overrides :meth:`SymbolicSpatialType._constant_to_json`: each part under its own
        name instead of the matrix entries.
        """
        return {
            self._rotational_part_name: self._rotational_part.to_np()[:3].tolist(),
            self._translational_part_name: self._translational_part.to_np()[
                :3
            ].tolist(),
        }

    @property
    def _rotational_part(self) -> Vector3Dimensional:
        """
        How the body turns.
        """
        return Vector3Dimensional(
            x=self[0], y=self[1], z=self[2], reference_frame=self.reference_frame
        )

    @property
    def _translational_part(self) -> Vector3Dimensional:
        """
        How the point of the body at the origin of the reference frame moves.
        """
        return Vector3Dimensional(
            x=self[3], y=self[4], z=self[5], reference_frame=self.reference_frame
        )

    @classmethod
    def from_parts(
        cls,
        *,
        rotational_part: Vector3Dimensional,
        translational_part: Vector3Dimensional,
    ) -> Self:
        """
        :param rotational_part: How the body turns.
        :param translational_part: How the point of the body at the origin of the frame
            both parts are given in moves.
        :return: The motion with these parts, given in their frame.
        :raises ReferenceFrameMismatchError: If the parts are given in different frames.
        """
        if translational_part.reference_frame is not rotational_part.reference_frame:
            raise ReferenceFrameMismatchError(
                expected_frame=rotational_part.reference_frame,
                actual_frame=translational_part.reference_frame,
                context="translational_part",
            )
        return cls(
            **{
                cls._rotational_part_name: rotational_part,
                cls._translational_part_name: translational_part,
            },
            reference_frame=rotational_part.reference_frame,
        )


@dataclass(eq=False, init=False, repr=False, kw_only=True)
class Displacement(VectorPair):
    """
    A rigid-body displacement: the transformation that rotates a body by
    :attr:`rotation_vector` about its origin and moves that origin by
    :attr:`translation`, both along the axes of the reference frame. Unlike a
    :class:`Twist`, it is not a velocity.
    """

    def __init__(
        self,
        *,
        rotation_vector: Vector3Dimensional | None = None,
        translation: Vector3Dimensional | None = None,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ) -> None:
        """
        :param rotation_vector: The axis the body turned around, scaled by the angle it
            turned by in radians. Defaults to no rotation.
        :param translation: Where the body's origin ended up, relative to where it
            started, in meters. Defaults to no translation.
        :param reference_frame: The frame along whose axes the body moved.
        """
        super().__init__(
            rotational_part=rotation_vector,
            translational_part=translation,
            reference_frame=reference_frame,
        )

    @classproperty
    def _rotational_part_name(cls) -> str:
        return "rotation_vector"

    @classproperty
    def _translational_part_name(cls) -> str:
        return "translation"

    @property
    def rotation_vector(self) -> Vector3Dimensional:
        """
        :return: The axis the body turned around, scaled by the angle it turned by in
            radians.
        """
        return self._rotational_part

    @property
    def translation(self) -> Vector3Dimensional:
        """
        :return: Where the body's origin ended up, relative to where it started, in
            meters.
        """
        return self._translational_part

    def to_transformation(self) -> HomogeneousTransformationMatrix3Dimensional:
        """
        :return: The rigid change that turns a body by :attr:`rotation_vector` about its
            origin and moves that origin by :attr:`translation`, from the reference
            frame to itself.
        """
        angle = sm.sqrt(self.rotation_vector.dot(other=self.rotation_vector))
        divisor = sm.if_eq_zero(angle, sm.Scalar(1), angle)
        return HomogeneousTransformationMatrix3Dimensional.from_xyz_axis_angle(
            x=self.translation.x,
            y=self.translation.y,
            z=self.translation.z,
            axis=Vector3Dimensional(
                x=self.rotation_vector.x / divisor,
                y=self.rotation_vector.y / divisor,
                z=self.rotation_vector.z / divisor,
            ),
            angle=angle,
            reference_frame=self.reference_frame,
            child_frame=self.reference_frame,
        )

    def apply_transformation(
        self, *, transformation: HomogeneousTransformationMatrix3Dimensional
    ) -> Self:
        """
        :param transformation: A rigid change whose child frame is this displacement's
            frame.
        :return: The same displacement, given in the target frame of
            ``transformation``: the rotation vector turns, and the translation is that
            of the displacement conjugated by ``transformation``, which also accounts
            for the origin lying off the axis of the turn.
        """
        rotation_vector = self.rotation_vector.apply_transformation(
            transformation=transformation
        )
        conjugated = (
            transformation @ self.to_transformation() @ transformation.inverse()
        )
        return self.from_parts(
            rotational_part=rotation_vector,
            translational_part=conjugated.translation,
        )


@dataclass(eq=False, init=False, repr=False, kw_only=True)
class RigidMotionRate(VectorPair, ABC):
    """
    How a rigid body moves per unit of a parameter: how it turns, in the rotational
    part, and how the point of the body at the origin of the reference frame moves, in
    the translational part, both along that frame's axes.
    """

    @classproperty
    def _series_rotation_angle(cls) -> float:
        r"""
        The rotation angle below which the left Jacobian's coefficients take three terms
        of their series: omitting the fourth costs what the closed forms' round-off does
        :cite:p:`todesco2023highly` (section 8):

        .. math::

            \frac{2 \varphi^6}{8!} = \frac{2 \varepsilon}{\varphi^2}
            \quad\Rightarrow\quad
            \varphi = (8!\,\varepsilon)^{1/8} \approx 0.042\ \text{rad},
            \qquad \varepsilon\text{: machine epsilon}
        """
        return (math.factorial(8) * sys.float_info.epsilon) ** (1 / 8)

    def apply_transformation(
        self, *, transformation: HomogeneousTransformationMatrix3Dimensional
    ) -> Self:
        """
        :param transformation: A rigid change whose child frame is this motion's frame.
        :return: The same motion, given in the target frame of ``transformation``: both
            parts turn, and the moved origin's motion gains the turn crossed with the
            shift between the origins, the adjoint action.
        """
        rotational_part = self._rotational_part.apply_transformation(
            transformation=transformation
        )
        translational_part = self._translational_part.apply_transformation(
            transformation=transformation
        ) + transformation.translation.cross(other=rotational_part)
        return self.from_parts(
            rotational_part=rotational_part, translational_part=translational_part
        )

    def _integrate(self, *, parameter_change: sm.ScalarData) -> Displacement:
        """
        The exponential of this rate times ``parameter_change``
        :cite:p:`sola2018micro` (equation (172)): the body turns by the
        rotational part times the change, and its origin moves by
        :meth:`_apply_left_jacobian` of the translational part times the change.

        :param parameter_change: How much the parameter of the rate changed.
        :return: The displacement of the body over that change, at this constant rate,
            finite, also in its derivatives, where the body does not turn.
        """
        rotation = self._rotational_part * parameter_change
        translation = self._translational_part * parameter_change
        return Displacement(
            rotation_vector=rotation,
            translation=self._apply_left_jacobian(
                rotation=rotation, translation=translation
            ),
            reference_frame=self.reference_frame,
        )

    def turns_body(self, *, tolerance: float = 0.0) -> bool:
        """
        :param tolerance: The length of the rotational part up to which the body counts
            as not turning, to absorb rounding errors.
        :return: Whether the body turns: whether the rotational part is longer than
            ``tolerance``.
        :raises HasFreeVariablesError: if the rate has free variables.
        """
        if not self.is_constant():
            raise HasFreeVariablesError(variables=self.free_variables())
        return bool(np.linalg.norm(self._rotational_part.to_np()[:3]) > tolerance)

    @classmethod
    def _apply_left_jacobian(
        cls, *, rotation: Vector3Dimensional, translation: Vector3Dimensional
    ) -> Vector3Dimensional:
        r"""
        :param rotation: The rotation vector :math:`r` the body turns by.
        :param translation: The vector :math:`t` the origin of the body would move by
            without turning.
        :return: Where the origin of the body ends up when it turns while it moves:
            :math:`t + a\,(r \times t) + b\,(r \times (r \times t))`, with :math:`a`
            from :meth:`_first_order_coefficient` and :math:`b` from
            :meth:`_second_order_coefficient`. This is the left Jacobian of :math:`r`
            applied to :math:`t` :cite:p:`eade2017lie` (section 3.2, equation (83)).
        """
        angle_squared = rotation.dot(other=rotation)
        first_order = rotation.cross(other=translation)
        second_order = rotation.cross(other=first_order)
        return (
            translation
            + first_order * cls._first_order_coefficient(angle_squared=angle_squared)
            + second_order * cls._second_order_coefficient(angle_squared=angle_squared)
        )

    @classmethod
    def _first_order_coefficient(cls, *, angle_squared: sm.Scalar) -> sm.Scalar:
        r"""
        The coefficient :math:`a` of :math:`r \times t` in the left Jacobian: above
        :attr:`_series_rotation_angle` the closed form, below it the first three terms
        of its series :cite:p:`eade2017lie` (section 3.2, equations (76) and (75)):

        .. math::

            a = \frac{1 - \cos\varphi}{\varphi^2}
            \approx \frac{1}{2!} - \frac{\varphi^2}{4!} + \frac{\varphi^4}{6!}

        :param angle_squared: :math:`\varphi^2`, the square of the angle the body
            turns by.
        """
        angle = sm.sqrt(angle_squared)
        series = (
            1 / math.factorial(2)
            - angle_squared / math.factorial(4)
            + angle_squared**2 / math.factorial(6)
        )
        closed_form = (1 - sm.cos(angle)) / angle_squared
        return sm.if_less(
            angle_squared, cls._series_rotation_angle**2, series, closed_form
        )

    @classmethod
    def _second_order_coefficient(cls, *, angle_squared: sm.Scalar) -> sm.Scalar:
        r"""
        The coefficient :math:`b` of :math:`r \times (r \times t)` in the left Jacobian:
        above :attr:`_series_rotation_angle` the closed form, below it the first three
        terms of its series :cite:p:`eade2017lie` (section 3.2, equations (76) and (75)):

        .. math::

            b = \frac{\varphi - \sin\varphi}{\varphi^3}
            \approx \frac{1}{3!} - \frac{\varphi^2}{5!} + \frac{\varphi^4}{7!}

        :param angle_squared: :math:`\varphi^2`, the square of the angle the body
            turns by.
        """
        angle = sm.sqrt(angle_squared)
        series = (
            1 / math.factorial(3)
            - angle_squared / math.factorial(5)
            + angle_squared**2 / math.factorial(7)
        )
        closed_form = (angle - sm.sin(angle)) / (angle_squared * angle)
        return sm.if_less(
            angle_squared, cls._series_rotation_angle**2, series, closed_form
        )


@dataclass(eq=False, init=False, repr=False, kw_only=True)
class Twist(RigidMotionRate):
    """
    A twist ``(ω, v)``: how fast a rigid body turns, and how fast the point of the body
    at the origin of the reference frame moves, both along that frame's axes and per
    unit of the parameter they are taken with respect to, usually time. Unlike a
    :class:`Displacement`, it is a velocity :cite:p:`lynch2017modern` (section 3.3.2).
    """

    def __init__(
        self,
        *,
        angular_velocity: Vector3Dimensional | None = None,
        linear_velocity: Vector3Dimensional | None = None,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ) -> None:
        """
        :param angular_velocity: The axis the body turns around, scaled by how fast it
            turns, in radians per unit of the parameter. Defaults to no turning.
        :param linear_velocity: How fast the point of the body at the origin of the
            reference frame moves, in meters per unit of the parameter. Defaults to
            standing still.
        :param reference_frame: The frame along whose axes both velocities are given.
        """
        super().__init__(
            rotational_part=angular_velocity,
            translational_part=linear_velocity,
            reference_frame=reference_frame,
        )

    @classproperty
    def _rotational_part_name(cls) -> str:
        return "angular_velocity"

    @classproperty
    def _translational_part_name(cls) -> str:
        return "linear_velocity"

    @property
    def angular_velocity(self) -> Vector3Dimensional:
        """
        :return: The axis the body turns around, scaled by how fast it turns, in radians
            per unit of the parameter.
        """
        return self._rotational_part

    @property
    def linear_velocity(self) -> Vector3Dimensional:
        """
        :return: How fast the point of the body at the origin of the reference frame
            moves, in meters per unit of the parameter.
        """
        return self._translational_part

    def to_displacement(self, *, duration: sm.ScalarData) -> Displacement:
        """
        :param duration: How long the body moved at this constant twist, in units of
            the parameter the twist is taken with respect to.
        :return: The displacement of the body after moving that long at this twist.
        """
        return self._integrate(parameter_change=duration)


@dataclass(eq=False, init=False, repr=False, kw_only=True)
class ScrewAxis(RigidMotionRate):
    """
    How a rigid body's pose changes per unit of a position that moves it along a screw
    axis: the axis's line, the pitch along it and the unit of the position. Unlike a
    :class:`Twist`, it is not a velocity: it holds whatever the speed of the position.
    """

    def __init__(
        self,
        *,
        rotation_per_unit_position: Vector3Dimensional | None = None,
        translation_per_unit_position: Vector3Dimensional | None = None,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ) -> None:
        """
        :param rotation_per_unit_position: The axis the body turns around, scaled by the
            angle it turns by per unit of position, in radians. Defaults to no turning.
        :param translation_per_unit_position: How far the point of the body at the
            origin of the reference frame moves per unit of position, in meters.
            Defaults to no moving.
        :param reference_frame: The frame along whose axes both parts are given.
        """
        super().__init__(
            rotational_part=rotation_per_unit_position,
            translational_part=translation_per_unit_position,
            reference_frame=reference_frame,
        )

    @classproperty
    def _rotational_part_name(cls) -> str:
        return "rotation_per_unit_position"

    @classproperty
    def _translational_part_name(cls) -> str:
        return "translation_per_unit_position"

    @property
    def rotation_per_unit_position(self) -> Vector3Dimensional:
        """
        :return: The axis the body turns around, scaled by the angle it turns by per
            unit of position, in radians.
        """
        return self._rotational_part

    @property
    def translation_per_unit_position(self) -> Vector3Dimensional:
        """
        :return: How far the point of the body at the origin of the reference frame
            moves per unit of position, in meters.
        """
        return self._translational_part

    @property
    def unit_direction(self) -> Vector3Dimensional:
        """
        :return: The unit vector along the axis: that of the rotation, or of the
            translation for an axis that does not turn the body
            :cite:p:`lynch2017modern` (section 3.3.2.2). The zero vector for a zero
            screw axis.
        """
        rotation = self.rotation_per_unit_position
        translation = self.translation_per_unit_position
        angle_per_unit_position = rotation.norm()
        result = sm.if_greater_zero(
            angle_per_unit_position,
            rotation.safe_division(other=angle_per_unit_position),
            translation.safe_division(other=translation.norm()),
        )
        result.reference_frame = self.reference_frame
        return result

    @classproperty
    def normalization_tolerance(cls) -> float:
        """
        How far the length of the rotation, or of the translation of an axis that does
        not turn the body, may lie from its normalized value, to absorb rounding errors.
        The same tolerance tells a unit rotation and no rotation apart.
        """
        return 1e-9

    @property
    def is_normalized(self) -> bool:
        """
        :return: Whether the screw axis is normalized as :cite:t:`lynch2017modern`
            define it (definition 3.24): the
            body turns by one radian per unit of position, or, if it does not turn,
            moves by one meter, each up to :attr:`normalization_tolerance`.
        :raises HasFreeVariablesError: if the screw axis has free variables.
        """
        if not self.is_constant():
            raise HasFreeVariablesError(variables=self.free_variables())
        tolerance = self.normalization_tolerance
        angle_per_unit_position = np.linalg.norm(self.rotation_per_unit_position[:3])
        if abs(angle_per_unit_position - 1) <= tolerance:
            return True
        distance_per_unit_position = np.linalg.norm(
            self.translation_per_unit_position[:3]
        )
        return bool(
            angle_per_unit_position <= tolerance
            and abs(distance_per_unit_position - 1) <= tolerance
        )

    @property
    def passes_through_origin(self) -> bool:
        """
        :return: Whether the axis passes through the origin of the reference frame,
            so that the translation is parallel to the rotation. A screw axis that does
            not turn the body has no line and passes through every point.
        :raises HasFreeVariablesError: if the screw axis has free variables.
        """
        if not self.is_constant():
            raise HasFreeVariablesError(variables=self.free_variables())
        rotation = self.rotation_per_unit_position[:3]
        translation = self.translation_per_unit_position[:3]
        return bool(np.allclose(np.cross(rotation, translation), 0))

    @property
    def translation_per_radian(self) -> sm.Scalar:
        r"""
        :return: How far the body advances along the axis per radian it turns, in
            meters: the pitch :math:`h = \omega^\top v / \lVert\omega\rVert^2`, with
            :math:`\omega` the rotation and :math:`v` the translation per unit of
            position :cite:p:`murray1994mathematical` (equation (2.42)).
            Infinite, as there, if the body does not turn.
        """
        rotation = self.rotation_per_unit_position
        squared_angle_per_unit_position = rotation.dot(other=rotation)
        return sm.if_greater_zero(
            squared_angle_per_unit_position,
            rotation.dot(other=self.translation_per_unit_position)
            / squared_angle_per_unit_position,
            sm.Scalar(np.inf),
        )

    @property
    def axis_point_closest_to_origin(self) -> Point3Dimensional:
        r"""
        :return: The point :math:`q = \omega \times v / \lVert\omega\rVert^2` of the
            axis, with :math:`\omega` the rotation and :math:`v` the translation per
            unit of position :cite:p:`murray1994mathematical` (equation (2.43)).
            It is orthogonal to :math:`\omega` and so the axis's point closest to the
            origin. If the body does not turn, the division by
            :math:`\lVert\omega\rVert^2 = 0` gives zero, the origin, through which the
            axis then runs, as there.
        """
        rotation = self.rotation_per_unit_position
        result = (
            rotation.cross(other=self.translation_per_unit_position)
            .safe_division(other=rotation.dot(other=rotation))
            .point_3_dimensional
        )
        result.reference_frame = self.reference_frame
        return result

    def to_twist(self, *, position_velocity: sm.ScalarData) -> Twist:
        """
        :param position_velocity: How fast the position changes, per unit of the
            parameter the twist is taken with respect to, usually time.
        :return: The twist of the body while its position changes that fast.
        """
        return Twist(
            angular_velocity=self.rotation_per_unit_position * position_velocity,
            linear_velocity=self.translation_per_unit_position * position_velocity,
            reference_frame=self.reference_frame,
        )

    def to_displacement(self, *, position: sm.ScalarData) -> Displacement:
        """
        :param position: How far the body moved along the screw axis, from zero.
        :return: The displacement of the body after moving that far along this screw
            axis.
        """
        return self._integrate(parameter_change=position)


@dataclass(eq=False, init=False, repr=False, kw_only=True)
class Pose3Dimensional(
    SymbolicSpatialValue[HomogeneousTransformationMatrix3Dimensional],
    Pose,
):
    """
    A position and an orientation, both given in one reference frame.
    """

    def __init__(
        self,
        position: Point3Dimensional | None = None,
        orientation: Quaternion | None = None,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ):
        """
        Initialize a 3D point with orientation and a reference frame in a kinematic
        structure.

        :param position: The 3D position of the point, represented as a Point3Dimensional object.
            If None, a default position is assumed.
        :param orientation: The orientation of the point in 3D space represented as a
            Quaternion. If None, default orientation is assumed.
        :param reference_frame: The reference frame (kinematic structure entity)
            relative to which this point is defined. This may be None if the point is
            not tied to any specific reference frame.
        """
        if position is None:
            position = Point3Dimensional()
        if orientation is None:
            orientation = Quaternion()
        transformation_matrix = (
            HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
                point=position, rotation_matrix=orientation.to_coordinate_change()
            )
        )
        self._casadi_sx = transformation_matrix._casadi_sx
        self.reference_frame = reference_frame
        super().__post_init__()

    def _verify_type(self):
        if self.shape != (4, 4):
            raise WrongDimensionsError(
                expected_dimensions=(4, 4), actual_dimensions=self.shape
            )
        self[3, :] = _ConstantMatrixParts.HOMOGENEOUS_BOTTOM_ROW

    @classmethod
    def _from_constant_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        reference_frame = cls._parse_optional_frame_from_json(
            data=data, frame=SpatialFrameKey.REFERENCE, **kwargs
        )
        return cls.from_xyz_quaternion(
            pos_x=data["position"][0],
            pos_y=data["position"][1],
            pos_z=data["position"][2],
            quat_x=data["rotation"][0],
            quat_y=data["rotation"][1],
            quat_z=data["rotation"][2],
            quat_w=data["rotation"][3],
            reference_frame=reference_frame,
        )

    def _constant_to_json(self) -> dict[str, Any]:
        return {
            "position": self.position.to_np().tolist(),
            "rotation": self.quaternion.to_np().tolist(),
        }

    @classmethod
    def from_xyz_rpy(
        cls,
        *,
        x: sm.ScalarData = 0,
        y: sm.ScalarData = 0,
        z: sm.ScalarData = 0,
        roll: sm.ScalarData = 0,
        pitch: sm.ScalarData = 0,
        yaw: sm.ScalarData = 0,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ) -> Self:
        """
        Creates a Pose3Dimensional object from position (x, y, z) and Euler angles (roll, pitch,
        yaw) values. The function also accepts optional reference and child frame
        parameters.

        :param x: The x-coordinate of the position
        :param y: The y-coordinate of the position
        :param z: The z-coordinate of the position
        :param roll: The rotation around the x-axis
        :param pitch: The rotation around the y-axis
        :param yaw: The rotation around the z-axis
        :param reference_frame: The reference frame for the transformation
        :return: A Pose3Dimensional object created using the provided position and orientation
            values
        """
        p = Point3Dimensional(x=x, y=y, z=z)
        r = Quaternion.from_rpy(roll=roll, pitch=pitch, yaw=yaw)
        return cls(p, r, reference_frame=reference_frame)

    @classmethod
    def from_xyz_quaternion(
        cls,
        *,
        pos_x: sm.ScalarData = 0,
        pos_y: sm.ScalarData = 0,
        pos_z: sm.ScalarData = 0,
        quat_x: sm.ScalarData = 0,
        quat_y: sm.ScalarData = 0,
        quat_z: sm.ScalarData = 0,
        quat_w: sm.ScalarData = 1,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ) -> Self:
        """
        Creates a :class:`Pose3Dimensional` from a position and a quaternion.

        :param pos_x: X coordinate of the position.
        :param pos_y: Y coordinate of the position.
        :param pos_z: Z coordinate of the position.
        :param quat_w: W component of the rotation quaternion.
        :param quat_x: X component of the rotation quaternion.
        :param quat_y: Y component of the rotation quaternion.
        :param quat_z: Z component of the rotation quaternion.
        :param reference_frame: The frame the pose is given in, if any.
        :return: The pose at the position with the rotation.
        """
        p = Point3Dimensional(x=pos_x, y=pos_y, z=pos_z)
        r = Quaternion(w=quat_w, x=quat_x, y=quat_y, z=quat_z)
        return cls(p, r, reference_frame=reference_frame)

    @classmethod
    def from_xyz_axis_angle(
        cls,
        *,
        x: sm.ScalarData = 0,
        y: sm.ScalarData = 0,
        z: sm.ScalarData = 0,
        axis: Vector3Dimensional | sm.NumericalVector = None,
        angle: sm.ScalarData = 0,
        reference_frame: CartesianFrame3Dimensional | None = None,
    ) -> Self:
        """
        Creates an instance of the class from x, y, z coordinates, axis and angle.

        This class method generates an object using provided spatial coordinates and a
        rotation defined by an axis and angle. The resulting object is defined with a
        specified reference frame and child frame.

        :param x: Initial x-coordinate.
        :param y: Initial y-coordinate.
        :param z: Initial z-coordinate.
        :param axis: Vector defining the axis of rotation. Defaults to Vector3Dimensional(0, 0, 1)
            if not specified.
        :param angle: Angle of rotation around the specified axis, in radians.
        :param reference_frame: Reference frame entity to be associated with the object.
        :return: An instance of the class with the specified transformations applied.
        """
        if axis is None:
            axis = Vector3Dimensional(0, 0, 1)
        elif not isinstance(axis, Vector3Dimensional):
            axis = Vector3Dimensional.from_iterable(data=axis)
        rotation_matrix = Quaternion.from_axis_angle(
            axis_angle=AxisAngle(axis=axis, angle=angle)
        )
        point = Point3Dimensional(x=x, y=y, z=z)
        return cls(
            position=point,
            orientation=rotation_matrix,
            reference_frame=reference_frame,
        )

    @property
    def x(self) -> sm.Scalar:
        return self[0, 3]

    @x.setter
    def x(self, value: sm.ScalarData):
        self[0, 3] = value

    @property
    def y(self) -> sm.Scalar:
        return self[1, 3]

    @property
    def roll(self) -> sm.Scalar:
        return self.rotation_matrix.rpy[0]

    @property
    def pitch(self) -> sm.Scalar:
        return self.rotation_matrix.rpy[1]

    @property
    def yaw(self) -> sm.Scalar:
        return self.rotation_matrix.rpy[2]

    @y.setter
    def y(self, value: sm.ScalarData):
        self[1, 3] = value

    @property
    def z(self) -> sm.Scalar:
        return self[2, 3]

    @z.setter
    def z(self, value: sm.ScalarData):
        self[2, 3] = value

    @property
    def position(self) -> Point3Dimensional:
        """
        The origin of the pose, given in :attr:`reference_frame`.
        """
        result = Point3Dimensional.from_casadi_sx(casadi_sx=self.casadi_sx[:4, 3])
        result.reference_frame = self.reference_frame
        return result

    @property
    def orientation(self) -> Quaternion:
        return self.quaternion

    @property
    def quaternion(self) -> Quaternion:
        return self.rotation_matrix.quaternion

    @property
    def axis_angle(self) -> AxisAngle:
        """
        :return: The orientation of this pose.
        """
        return self.quaternion.axis_angle

    @property
    def rotation_matrix(self) -> RotationMatrix:
        """
        :return: The orientation of this pose.
        """
        return RotationMatrix(data=self, reference_frame=self.reference_frame)

    def to_coordinate_change(self) -> HomogeneousTransformationMatrix3Dimensional:
        return HomogeneousTransformationMatrix3Dimensional(
            data=self, reference_frame=self.reference_frame
        )

    @classmethod
    def from_coordinate_change(
        cls, *, change: HomogeneousTransformationMatrix3Dimensional
    ) -> Pose3Dimensional:
        return change.pose

    def __hash__(self):
        if self.is_constant():
            return hash(
                (
                    *self.position.to_np().tolist(),
                    *self.quaternion.to_np().tolist(),
                    self.reference_frame,
                )
            )
        return super().__hash__()


@sm.substitution_cache
def rotation_matrix_to_quaternion(rotation_matrix: Matrix) -> sm.Vector:
    """
    Convert a rotation matrix, dividing by a component of the quaternion that is far from
    zero, so the conversion stays numerically stable.

    :param rotation_matrix: The 4x4 matrix of the rotation.
    :return: The x, y, z and w components of the quaternion describing the same rotation.
    """
    quaternion = sm.Vector(data=(0, 0, 0, 0))
    trace = rotation_matrix.trace()
    rotation_trace = trace - rotation_matrix[3, 3]

    diagonal_y_minus_x = rotation_matrix[1, 1] - rotation_matrix[0, 0]

    # The entries are named by the axis with the largest diagonal entry and the two axes
    # that follow it, going from z back to x.
    entry_largest_largest = sm.if_greater_zero(
        diagonal_y_minus_x, rotation_matrix[1, 1], rotation_matrix[0, 0]
    )
    entry_largest_next = sm.if_greater_zero(
        diagonal_y_minus_x, rotation_matrix[1, 2], rotation_matrix[0, 1]
    )
    entry_largest_last = sm.if_greater_zero(
        diagonal_y_minus_x, rotation_matrix[1, 0], rotation_matrix[0, 2]
    )

    entry_next_largest = sm.if_greater_zero(
        diagonal_y_minus_x, rotation_matrix[2, 1], rotation_matrix[1, 0]
    )
    entry_next_next = sm.if_greater_zero(
        diagonal_y_minus_x, rotation_matrix[2, 2], rotation_matrix[1, 1]
    )
    entry_next_last = sm.if_greater_zero(
        diagonal_y_minus_x, rotation_matrix[2, 0], rotation_matrix[1, 2]
    )

    entry_last_largest = sm.if_greater_zero(
        diagonal_y_minus_x, rotation_matrix[0, 1], rotation_matrix[2, 0]
    )
    entry_last_next = sm.if_greater_zero(
        diagonal_y_minus_x, rotation_matrix[0, 2], rotation_matrix[2, 1]
    )
    entry_last_last = sm.if_greater_zero(
        diagonal_y_minus_x, rotation_matrix[0, 0], rotation_matrix[2, 2]
    )

    diagonal_z_minus_larger = rotation_matrix[2, 2] - entry_largest_largest

    entry_largest_largest = sm.if_greater_zero(
        diagonal_z_minus_larger, rotation_matrix[2, 2], entry_largest_largest
    )
    entry_largest_next = sm.if_greater_zero(
        diagonal_z_minus_larger, rotation_matrix[2, 0], entry_largest_next
    )
    entry_largest_last = sm.if_greater_zero(
        diagonal_z_minus_larger, rotation_matrix[2, 1], entry_largest_last
    )

    entry_next_largest = sm.if_greater_zero(
        diagonal_z_minus_larger, rotation_matrix[0, 2], entry_next_largest
    )
    entry_next_next = sm.if_greater_zero(
        diagonal_z_minus_larger, rotation_matrix[0, 0], entry_next_next
    )
    entry_next_last = sm.if_greater_zero(
        diagonal_z_minus_larger, rotation_matrix[0, 1], entry_next_last
    )

    entry_last_largest = sm.if_greater_zero(
        diagonal_z_minus_larger, rotation_matrix[1, 2], entry_last_largest
    )
    entry_last_next = sm.if_greater_zero(
        diagonal_z_minus_larger, rotation_matrix[1, 0], entry_last_next
    )
    entry_last_last = sm.if_greater_zero(
        diagonal_z_minus_larger, rotation_matrix[1, 1], entry_last_last
    )

    four_times_squared_component = sm.if_greater_zero(
        rotation_trace,
        trace,
        entry_largest_largest
        - (entry_next_next + entry_last_last)
        + rotation_matrix[3, 3],
    )
    quaternion[0] = sm.if_greater_zero(
        rotation_trace,
        rotation_matrix[2, 1] - rotation_matrix[1, 2],
        sm.if_greater_zero(
            diagonal_z_minus_larger,
            entry_largest_next + entry_next_largest,
            sm.if_greater_zero(
                diagonal_y_minus_x,
                entry_last_largest + entry_largest_last,
                four_times_squared_component,
            ),
        ),
    )
    quaternion[1] = sm.if_greater_zero(
        rotation_trace,
        rotation_matrix[0, 2] - rotation_matrix[2, 0],
        sm.if_greater_zero(
            diagonal_z_minus_larger,
            entry_last_largest + entry_largest_last,
            sm.if_greater_zero(
                diagonal_y_minus_x,
                four_times_squared_component,
                entry_largest_next + entry_next_largest,
            ),
        ),
    )
    quaternion[2] = sm.if_greater_zero(
        rotation_trace,
        rotation_matrix[1, 0] - rotation_matrix[0, 1],
        sm.if_greater_zero(
            diagonal_z_minus_larger,
            four_times_squared_component,
            sm.if_greater_zero(
                diagonal_y_minus_x,
                entry_largest_next + entry_next_largest,
                entry_last_largest + entry_largest_last,
            ),
        ),
    )
    quaternion[3] = sm.if_greater_zero(
        rotation_trace, four_times_squared_component, entry_last_next - entry_next_last
    )

    quaternion *= 0.5 / sm.sqrt(four_times_squared_component * rotation_matrix[3, 3])
    return quaternion


@lru_cache(maxsize=None)
def _compiled_rotation_matrix_to_quaternion() -> ca.Function:
    """
    :return: :func:`rotation_matrix_to_quaternion` as a numeric function of the entries
        of a 4x4 matrix, which any thread may call.
    """
    with sm.CasadiLock():
        matrix = ca.SX.sym("rotation_matrix", 4, 4)
        quaternion = rotation_matrix_to_quaternion(
            sm.Matrix.from_casadi_sx(casadi_sx=matrix)
        )
        return ca.Function(
            "rotation_matrix_to_quaternion", [matrix], [quaternion.casadi_sx]
        )
