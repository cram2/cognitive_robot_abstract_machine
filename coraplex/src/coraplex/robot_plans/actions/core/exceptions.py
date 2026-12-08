"""
The exceptions raised by the core actions.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from coraplex.plans.failures import PlanFailure
from krrood.exceptions import DataclassException

if TYPE_CHECKING:
    from coraplex.robot_plans.actions.core.misc import DetectAction
    from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
    from semantic_digital_twin.robots.robot_part_mixins import HasTwoFingers
    from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
    from semantic_digital_twin.world_description.connections import (
        ActiveConnection1DOF,
        ScrewAxisConnection,
    )
    from semantic_digital_twin.world_description.world_entity import Body

# %% detecting


@dataclass(kw_only=True)
class DetectionTargetMissing(DataclassException):
    """
    Raised when a detection is given neither the type of object to look for nor the box
    to look in.
    """

    instance: DetectAction
    """
    The detection that has no target.
    """

    def error_message(self) -> str:
        return f"{self.instance} has neither an object type nor a detection box."

    def suggest_correction(self) -> str:
        return "provide the type of object to detect, a box to detect in, or both."


# %% sending the fingers to a width


@dataclass(kw_only=True)
class WidthBeyondGripperOpening(DataclassException):
    """
    Raised when the fingers of a gripper are sent to a width wider than the gripper
    opens.
    """

    gripper: HasTwoFingers
    """
    The gripper whose fingers were sent.
    """

    width: float
    """
    How far apart the fingertips' facing surfaces were sent to stand, in metres.
    """

    def error_message(self) -> str:
        return (
            f"{self.gripper.name} opens only {self.gripper.separation_when_open:.3f} m "
            f"wide, but its fingers were sent {self.width:.3f} m apart."
        )

    def suggest_correction(self) -> str:
        return (
            "grasp the object across a side narrower than the gripper opens, or with a "
            "gripper that opens wider."
        )


# %% driving along a planned path


@dataclass(kw_only=True)
class NavigationGoalOutsideFreeSpace(PlanFailure):
    """
    Raised when a drive along a planned path is sent to a goal its base cannot stand on,
    because furniture or a wall is too close to it or it lies beyond the floor the robot
    drives on.
    """

    goal: Pose2Dimensional
    """
    The goal the drive was sent to.
    """

    def error_message(self) -> str:
        """
        :return: Where the goal lies, in place of the generic message of
            :meth:`~coraplex.plans.failures.PlanFailure.error_message`.
        """
        return (
            f"The navigation goal at {self.goal.position} lies outside the free space "
            f"the robot's base can stand in."
        )

    def suggest_correction(self) -> str:
        """
        :return: How to choose a goal the base can stand at, where
            :meth:`~coraplex.plans.failures.PlanFailure.suggest_correction` suggests
            nothing.
        """
        return (
            "choose a goal farther from furniture and walls, or a smaller obstacle "
            "clearance."
        )


# %% screwing


@dataclass(kw_only=True)
class MissingSingleDegreeOfFreedomConnection(DataclassException):
    """
    Raised when a screw body has no single-degree-of-freedom parent connection to drive.
    """

    body: Body
    """
    The body expected to hang from a single-degree-of-freedom parent connection.
    """

    def error_message(self) -> str:
        return (
            f"{self.body.name} has no single-degree-of-freedom parent connection to "
            "drive."
        )

    def suggest_correction(self) -> str:
        return (
            "connect the screw body to its counterpart with a helical "
            "ScrewAxisConnection."
        )


@dataclass(kw_only=True)
class UnsupportedScrewConnection(DataclassException):
    """
    Raised when joint-driven screwing is given a connection that couples no translation
    to its rotation.
    """

    connection: ActiveConnection1DOF
    """
    The parent connection found on the screw body.
    """

    def error_message(self) -> str:
        return (
            f"{type(self.connection).__name__} couples no translation to its rotation; "
            "joint-driven screwing needs a helical ScrewAxisConnection."
        )

    def suggest_correction(self) -> str:
        return (
            "use a helical ScrewAxisConnection between the screw body and its "
            "counterpart."
        )


@dataclass(kw_only=True)
class MissingScrewDisplacement(DataclassException):
    """
    Raised when a screw joint goal is requested without either turns or travel distance.
    """

    connection: ScrewAxisConnection
    """
    The screw connection whose goal displacement was omitted.
    """

    def error_message(self) -> str:
        return f"No turns or travel_distance was given for screw connection {self.connection.name}."

    def suggest_correction(self) -> str:
        return "specify either turns or travel_distance."


@dataclass(kw_only=True)
class NegativeScrewTurns(DataclassException):
    """
    Raised when a non-negative revolution count for screwing inwards is given as
    negative.
    """

    turns: float
    """
    The negative revolution count that was given.
    """

    def error_message(self) -> str:
        return f"turns must not be negative, got {self.turns}."

    def suggest_correction(self) -> str:
        return "pass non-negative turns, or pass a signed travel_distance."


@dataclass(kw_only=True)
class NonToolGraspForScrewing(DataclassException):
    """
    Raised when a screwing action receives a tool grasp whose graspable is not a
    :class:`~semantic_digital_twin.semantic_annotations.semantic_annotations.Tool`.
    """

    graspable: IsGraspable
    """
    The graspable passed as the held tool.
    """

    def error_message(self) -> str:
        return (
            f"Expected tool_grasp.graspable to be a Tool, got "
            f"{type(self.graspable).__name__}."
        )

    def suggest_correction(self) -> str:
        return "pass a GraspCandidate on a Tool such as a Screwdriver."
