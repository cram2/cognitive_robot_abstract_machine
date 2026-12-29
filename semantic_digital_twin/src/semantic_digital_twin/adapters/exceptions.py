"""
Exceptions of the adapters that read worlds from files and export them to simulators.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from physics_simulators.mujoco_simulator import (
    HeadlessGraphicsBackend,
    MujocoEnvironmentVariable,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import ParsingError, UsageError

if TYPE_CHECKING:
    from semantic_digital_twin.collision_checking.collision_matrix import (
        CollisionCheck,
    )


@dataclass(kw_only=True)
class UnsupportedFBXAxis(ParsingError):
    """
    Raised when the global settings of an FBX file name an axis that does not exist.
    """

    axis_index: int = field(kw_only=True)
    """
    The index of the axis.
    """

    sign: int = field(kw_only=True)
    """
    The direction of the axis.
    """

    def error_message(self) -> str:
        return f"FBX axis index {self.axis_index} with sign {self.sign} names no coordinate axis."

    def suggest_correction(self) -> str:
        return "Use an axis index of 0, 1 or 2 and a sign of 1 or -1."


@dataclass(kw_only=True)
class UnexpectedArrayShape(ParsingError):
    """
    Raised when an array does not have the shape its use requires.
    """

    array_name: str = field(kw_only=True)
    """
    The name of the array.
    """

    expected_shape: str = field(kw_only=True)
    """
    The shape the array must have, with letters standing for any size.
    """

    actual_shape: list[int] = field(kw_only=True)
    """
    The shape the array has.
    """

    def error_message(self) -> str:
        return f"{self.array_name} has shape {tuple(self.actual_shape)}, but must have shape {self.expected_shape}."

    def suggest_correction(self) -> str:
        return f"Pass {self.array_name} with shape {self.expected_shape}."


@dataclass(kw_only=True)
class ScrewJointUnsupportedByMujocoError(UsageError):
    """
    Raised when a connection that rotates and translates at once is exported to MuJoCo,
    which has hinge and slide joints but no helical joint.
    """

    connection_name: PrefixedName
    """
    The name of the helical connection that was exported.
    """

    def error_message(self) -> str:
        return (
            f"MuJoCo has no joint for the helical connection '{self.connection_name}'."
        )

    def suggest_correction(self) -> str:
        return (
            "export only connections whose screw axis behaves like a revolute or "
            "prismatic connection."
        )


@dataclass(kw_only=True)
class SimulatedCameraNameTakenError(UsageError):
    """
    Raised when the simulation builds a camera of the world, named as its optical frame,
    and another body already holds a camera of that name.
    """

    camera_name: str
    """
    The name of the camera the simulation builds.
    """

    body_name: str
    """
    The name of the body that holds a camera of that name.
    """

    def error_message(self) -> str:
        return (
            f"The simulation builds the camera '{self.camera_name}' on the optical frame "
            f"of that name, but the body '{self.body_name}' holds a camera of that name."
        )

    def suggest_correction(self) -> str:
        return "rename the camera that body carries as a simulator property."


@dataclass(kw_only=True)
class OffscreenRenderingUnavailableError(UsageError):
    """
    Raised when camera images are to be rendered where MuJoCo can create no OpenGL
    context: no headless graphics backend is selected and no display is available.
    """

    def error_message(self) -> str:
        return (
            "MuJoCo can create no OpenGL context to render camera images with: no "
            "headless graphics backend is selected and no display is available."
        )

    def suggest_correction(self) -> str:
        return (
            f"set the environment variable "
            f"{MujocoEnvironmentVariable.GRAPHICS_BACKEND.value} to "
            f"{HeadlessGraphicsBackend.EGL.value} before MuJoCo is imported."
        )


@dataclass(kw_only=True)
class DisabledPairsWithoutMatchingReasons(UsageError):
    """
    Raised when a self-collision matrix is saved with reasons that are not for exactly
    the pairs it disables.
    """

    pairs_without_reason: list[CollisionCheck]
    """
    The pairs the matrix disables that have no reason.
    """

    reasons_of_enabled_pairs: list[CollisionCheck]
    """
    The pairs that have a reason, but that the matrix does not disable.
    """

    def error_message(self) -> str:
        return (
            f"Disabled pairs without a reason: "
            f"{self._link_names(collision_checks=self.pairs_without_reason)}; "
            f"reasons for pairs that are not disabled: "
            f"{self._link_names(collision_checks=self.reasons_of_enabled_pairs)}."
        )

    def suggest_correction(self) -> str:
        return "Give a reason for every pair the matrix disables, and for no other."

    @staticmethod
    def _link_names(*, collision_checks: list[CollisionCheck]) -> list[list[str]]:
        """
        :param collision_checks: Pairs of links.
        :return: The names of the links of each pair, each sorted.
        """
        return [
            sorted(body.name.name for body in collision_check.bodies())
            for collision_check in collision_checks
        ]
