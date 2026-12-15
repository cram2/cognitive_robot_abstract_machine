"""
Errors in spatial ray queries.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass
from krrood.exceptions import DataclassException


# %% Ray query inputs
@dataclass(kw_only=True)
class RayPointShapeMismatch(DataclassException):
    """
    Ray origins and targets describe different numbers of spatial points.
    """

    origin_shape: tuple[int, ...]
    """
    Shape of the ray-origin point array.
    """

    target_shape: tuple[int, ...]
    """
    Shape of the ray-target point array.
    """

    def error_message(self) -> str:
        """
        Identify the incompatible ray-point arrays.
        """
        return f"Ray origin shape {self.origin_shape} differs from target shape {self.target_shape}."

    def suggest_correction(self) -> str:
        """
        Describe matching ray query inputs.
        """
        return "Supply one target point for every origin point."


# %% Camera rendering inputs
@dataclass(kw_only=True)
class UnsupportedCameraProjection(DataclassException):
    """
    The requested projection cannot be represented by the rendering mode.
    """

    reason: str
    """
    Projection constraint violated by the camera calibration.
    """

    def error_message(self) -> str:
        return f"Unsupported camera projection: {self.reason}."

    def suggest_correction(self) -> str:
        return "Use a calibration supported by the selected rendering mode."


# %% Sphere approximation inputs
@dataclass(kw_only=True)
class ShapeEnclosesNoVolume(DataclassException):
    """
    A shape's mesh does not bound a volume, so no point can be said to lie inside it.
    """

    face_count: int
    """
    Number of faces of the mesh that encloses no volume.
    """

    def error_message(self) -> str:
        return f"The mesh with {self.face_count} faces is not a closed, consistently oriented surface."

    def suggest_correction(self) -> str:
        return "Repair the mesh so it is watertight, or approximate its convex hull instead."


@dataclass(kw_only=True)
class InvalidSphereCount(DataclassException):
    """
    The number of spheres asked for cannot be placed on the interior samples drawn.
    """

    sphere_count: int
    """
    The number of spheres asked for.
    """

    interior_point_count: int
    """
    The number of points drawn inside the mesh, each of which can seed at most one
    sphere.
    """

    def error_message(self) -> str:
        return f"Cannot fit {self.sphere_count} spheres on {self.interior_point_count} interior points."

    def suggest_correction(self) -> str:
        return "Ask for at least one sphere and at most as many spheres as interior points."


@dataclass(kw_only=True)
class InvalidRadiusLimits(DataclassException):
    """
    No sphere can have a radius within the limits.
    """

    minimum_radius: float
    """
    The smallest radius allowed, in meters.
    """

    maximum_radius: float
    """
    The largest radius allowed, in meters.
    """

    def error_message(self) -> str:
        return (
            f"Cannot fit spheres with a radius from {self.minimum_radius} m to "
            f"{self.maximum_radius} m."
        )

    def suggest_correction(self) -> str:
        return (
            "Use a smallest radius that is finite, not negative and at most the "
            "largest one, which has to be above zero and may be infinite."
        )
