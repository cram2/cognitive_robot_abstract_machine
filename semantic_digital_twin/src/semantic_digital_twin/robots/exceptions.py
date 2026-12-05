"""
Errors raised when a robot or one of its parts is set up inconsistently, or asked for
something it cannot do.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from krrood.exceptions import DataclassException
from semantic_digital_twin.exceptions import UsageError

if TYPE_CHECKING:
    from semantic_digital_twin.robots.input_source import InputSource
    from semantic_digital_twin.robots.robot_part_mixins import RobotPartMixin
    from semantic_digital_twin.robots.robot_parts import AbstractRobot

# %% assumptions a robot part makes about what is attached to it


@dataclass(kw_only=True)
class RobotPartValidationError(UsageError):
    """
    Raised when a robot part does not carry what one of its mixins assumes.
    """

    robot_part: RobotPartMixin
    """
    The part whose assumption does not hold.
    """

    def error_message(self) -> str:
        return f"Robot part: {self.robot_part} could not be validated"

    def suggest_correction(self) -> str:
        return ""


# %% a required child that is not attached


@dataclass(kw_only=True)
class MissingEndEffectorError(RobotPartValidationError):
    """
    Raised when a robot part has no end effector attached.
    """

    def error_message(self) -> str:
        return f"{type(self.robot_part).__name__} has no end effector."


@dataclass(kw_only=True)
class MissingMobileBaseError(RobotPartValidationError):
    """
    Raised when a robot part has no mobile base attached.
    """

    def error_message(self) -> str:
        return f"{type(self.robot_part).__name__} has no mobile base."


@dataclass(kw_only=True)
class MissingTorsoError(RobotPartValidationError):
    """
    Raised when a robot part has no torso attached.
    """

    def error_message(self) -> str:
        return f"{type(self.robot_part).__name__} has no torso."


@dataclass(kw_only=True)
class MissingNeckError(RobotPartValidationError):
    """
    Raised when a robot part has no neck attached.
    """

    def error_message(self) -> str:
        return f"{type(self.robot_part).__name__} has no neck."


@dataclass(kw_only=True)
class MissingLidarError(RobotPartValidationError):
    """
    Raised when a robot part has no lidar attached.
    """

    def error_message(self) -> str:
        return f"{type(self.robot_part).__name__} has no lidar."


@dataclass(kw_only=True)
class MissingSensorsError(RobotPartValidationError):
    """
    Raised when a robot part has no sensors attached.
    """

    def error_message(self) -> str:
        return f"{type(self.robot_part).__name__} has no sensors."


# %% a number of children the mixin does not allow


@dataclass(kw_only=True)
class TooFewFingersError(RobotPartValidationError):
    """
    Raised when a robot part has fewer fingers than its mixin allows.
    """

    minimum_count: int
    """
    How many fingers the mixin requires at least.
    """

    actual_count: int
    """
    How many fingers are attached.
    """

    def error_message(self) -> str:
        return (
            f"{type(self.robot_part).__name__} has {self.actual_count} fingers, "
            f"but at least {self.minimum_count} are required."
        )

    def suggest_correction(self) -> str:
        return "use HasTwoFingers if this part is supposed to have exactly two fingers."


@dataclass(kw_only=True)
class UnexpectedFingerCountError(RobotPartValidationError):
    """
    Raised when a robot part has a different number of fingers than its mixin allows.
    """

    expected_count: int
    """
    How many fingers the mixin requires.
    """

    actual_count: int
    """
    How many fingers are attached.
    """

    def error_message(self) -> str:
        return (
            f"{type(self.robot_part).__name__} has {self.actual_count} fingers, "
            f"but exactly {self.expected_count} are required."
        )


@dataclass(kw_only=True)
class TooFewArmsError(RobotPartValidationError):
    """
    Raised when a robot part has fewer arms than its mixin allows.
    """

    minimum_count: int
    """
    How many arms the mixin requires at least.
    """

    actual_count: int
    """
    How many arms are attached.
    """

    def error_message(self) -> str:
        return (
            f"{type(self.robot_part).__name__} has {self.actual_count} arms, "
            f"but at least {self.minimum_count} are required."
        )

    def suggest_correction(self) -> str:
        return (
            "use HasOneArm if this part is supposed to have one arm, or HasLeftRightArm "
            "if it is supposed to have a left and a right one."
        )


@dataclass(kw_only=True)
class UnexpectedArmCountError(RobotPartValidationError):
    """
    Raised when a robot part has a different number of arms than its mixin allows.
    """

    expected_count: int
    """
    How many arms the mixin requires.
    """

    actual_count: int
    """
    How many arms are attached.
    """

    def error_message(self) -> str:
        return (
            f"{type(self.robot_part).__name__} has {self.actual_count} arms, "
            f"but exactly {self.expected_count} are required."
        )


# %% where a part is read from


@dataclass(kw_only=True)
class MissingInputSourceError(RobotPartValidationError):
    """
    Raised when nothing says where a robot part is read from.
    """

    def error_message(self) -> str:
        return f"{type(self.robot_part).__name__} was not told where it is read from."

    def suggest_correction(self) -> str:
        return (
            "call use_simulated_source() to read it from the world it stands in, or "
            "use_real_source() to read it from the robot itself."
        )


@dataclass(kw_only=True)
class UnexpectedInputSourceError(RobotPartValidationError):
    """
    Raised when a robot part is handed a source of a kind it cannot be read from.
    """

    source: InputSource
    """
    The source the part was handed.
    """

    expected_source_family: type[InputSource]
    """
    The kind of source the part can be read from.
    """

    def error_message(self) -> str:
        return (
            f"{type(self.robot_part).__name__} is read from a "
            f"{self.expected_source_family.__name__}, not from a "
            f"{type(self.source).__name__}."
        )


@dataclass(kw_only=True)
class UndeclaredTopicError(RobotPartValidationError):
    """
    Raised when a robot part is switched onto its robot without naming a topic, and its
    description declares none.
    """

    def error_message(self) -> str:
        return (
            f"{type(self.robot_part).__name__} declares no topic its robot publishes "
            f"its state on."
        )

    def suggest_correction(self) -> str:
        return (
            "pass the topic to use_real_source, or declare topic_name on the part so "
            "the whole robot can be switched at once."
        )


@dataclass(kw_only=True)
class MissingDriveConnectionError(RobotPartValidationError):
    """
    Raised when the drive of a mobile base is needed, but its robot is not attached to
    its parent by a drive.
    """

    def error_message(self) -> str:
        return f"{type(self.robot_part).__name__} is not moved by a drive."


# %% Robot annotation consistency
@dataclass(kw_only=True)
class InvalidRobotAnnotation(UsageError):
    """
    A robot annotation violates a world or part ownership constraint.
    """

    reason: str
    """
    Constraint violated by the robot annotation.
    """

    def error_message(self) -> str:
        return self.reason

    def suggest_correction(self) -> str:
        return "Restore consistent world entities, a default camera and robot part ownership."


# %% a robot without a description


@dataclass(kw_only=True)
class RobotDescriptionMissingError(UsageError):
    """
    Raised when a robot is read from its description, but its class declares no
    description file.
    """

    robot_class: type[AbstractRobot]
    """
    The robot class that declares no description file.
    """

    def error_message(self) -> str:
        return f"{self.robot_class.__name__} declares no description file."

    def suggest_correction(self) -> str:
        return (
            "Give the robot specification a parser of the robot's description, or "
            "use a robot class that declares its description file."
        )


@dataclass(kw_only=True)
class StartPoseWithoutMobileBaseError(UsageError):
    """
    Raised when a robot without a mobile base is given a start pose relative to an
    odometry frame it does not have.
    """

    robot_class: type[AbstractRobot]
    """
    The robot class without a mobile base.
    """

    def error_message(self) -> str:
        return (
            f"{self.robot_class.__name__} has no mobile base, so it has no odometry "
            f"frame a start pose could be relative to."
        )

    def suggest_correction(self) -> str:
        return "Place the robot with its localization pose instead."


# %% a pose an arm does not reach


@dataclass(kw_only=True)
class HSRBToolFrameHeightUnreachableError(UsageError):
    """
    Raised when the HSR's arm is asked to put its tool frame at a height that no
    position of its arm lift and flex puts it at, tilted as asked.
    """

    tool_height: float
    """
    The height above the HSR's root the tool frame was to be at.
    """

    def error_message(self) -> str:
        return (
            f"The HSR's arm puts its tool frame {self.tool_height:.3f} m above its "
            f"root at no position of its arm lift and flex, tilted as asked."
        )

    def suggest_correction(self) -> str:
        return "Ask for a height between the arm lift's lowest and highest reach."
