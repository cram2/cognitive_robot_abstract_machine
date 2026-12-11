"""
Cartesian frames, and the spaces they chart, that tests build values on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID, uuid4

from krrood.adapters.deserialized_object_tracker import DeserializedObjectTracker
from krrood.patterns.identifier_and_name import HasID, HasName
from krrood_spatial_math.cartesian_frame_3_dimensional import (
    CartesianFrame3Dimensional,
    CartesianFrame3DimensionalResolver,
)
from krrood_spatial_math.coordinate_system import GenericCoordinateRepresentation
from krrood_spatial_math.embedded_plane import EmbeddedPlane
from krrood_spatial_math.exceptions import ReferenceFrameMismatchError
from krrood_spatial_math.space import EuclideanSpace
from krrood_spatial_math.spatial_types import Vector3Dimensional

# %% a space frames chart


@dataclass(eq=False, kw_only=True)
class Room(EuclideanSpace):
    """
    A three-dimensional Euclidean space, told apart from other rooms only by identity.
    """


# %% frames told apart by name


@dataclass(eq=False, kw_only=True)
class NamedFrame(CartesianFrame3Dimensional[str]):
    """
    A Cartesian frame that only has a name, so it knows no change to any other frame and
    expresses only values already given in it.
    """

    name: str
    """
    What the frame is called.
    """

    space: EuclideanSpace | None = None
    """
    The space the frame charts.
    """

    id: UUID = field(default_factory=uuid4)
    """
    The identifier serialized coordinate representations refer to the frame with.
    """

    def transform_into_own_frame(
        self, *, value: GenericCoordinateRepresentation
    ) -> GenericCoordinateRepresentation:
        if value.reference_frame is not self:
            raise ReferenceFrameMismatchError(
                expected_frame=self, actual_frame=value.reference_frame
            )
        return value

    @property
    def z_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.Z(reference_frame=self)

    @property
    def embedded_plane(self) -> EmbeddedPlane:
        """
        The x-y plane of this frame itself, as it knows of no frame it moves with.
        """
        return EmbeddedPlane(frame_3_dimensional=self)


# %% finding frames while deserializing


@dataclass(kw_only=True)
class KnownFrames(
    DeserializedObjectTracker[UUID, NamedFrame], CartesianFrame3DimensionalResolver
):
    """
    The frames the reader of a document already has.
    """


# %% frames that extend objects named before they are identified


@dataclass(eq=False, kw_only=True)
class NamedThing(HasName[str]):
    """
    An object that is named whether or not it has an identifier.
    """

    name: str
    """
    What the object is called.
    """


@dataclass(eq=False, kw_only=True)
class IdentifiedNamedThing(NamedThing, HasID):
    """
    A named object that also has an identifier, given after its name.
    """

    id: UUID = field(default_factory=uuid4)
    """
    The identifier given after the name.
    """


@dataclass(eq=False, kw_only=True)
class ThingFrame(IdentifiedNamedThing, CartesianFrame3Dimensional[str]):
    """
    A Cartesian frame that extends an object named before it is identified.
    """

    space: EuclideanSpace | None = None
    """
    The space the frame charts.
    """
