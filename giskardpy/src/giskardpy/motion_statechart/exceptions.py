"""
The errors a motion statechart raises while it is built or run.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from krrood.exceptions import DataclassException
from semantic_digital_twin.collision_checking.collision_variable_managers import (
    ViolatedCollision,
)

if TYPE_CHECKING:
    from giskardpy.motion_statechart.graph_node import ConvergingTask
    from giskardpy.motion_statechart.monitors.grasp_monitors import StillGrasping
    from giskardpy.motion_statechart.monitors.progress_monitors import (
        BlockedPositionLimit,
        StillProgressing,
    )
    from semantic_digital_twin.datastructures.definitions import GripperState
    from semantic_digital_twin.robots.robot_parts import AbstractRobot, EndEffector
    from semantic_digital_twin.world_description.world_entity import (
        KinematicStructureEntity,
    )
from cramph.exceptions import StatechartError, NodeInitializationError


@dataclass(kw_only=True)
class CollisionViolatedError(DataclassException):
    """
    Raised when bodies came closer to each other than their collision threshold allows.
    """

    violated_collisions: list[ViolatedCollision]
    """
    Every collision that came closer than its violated distance.
    """

    def error_message(self) -> str:
        violations = "".join(
            f"{str(violation.closest_points.body_a.name), str(violation.closest_points.body_b.name)}: "
            f"{violation.closest_points.distance} < {violation.violated_distance}\n"
            for violation in self.violated_collisions
        )
        return f"Violated collision constraints: \n{violations}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class MotionStatechartError(StatechartError, ABC):
    """
    Base class for errors in the motion statechart that concern motion control.
    """


@dataclass(kw_only=True)
class WorldStateArrayReplacedError(MotionStatechartError):
    """
    Raised when the world replaced its state array while a motion statechart was
    compiled against it.
    """

    compiled_degrees_of_freedom: int
    """
    Number of degrees of freedom the motion statechart was compiled against.
    """

    current_degrees_of_freedom: int
    """
    Number of degrees of freedom the world holds now.
    """

    def error_message(self) -> str:
        return (
            f"The world replaced its state array, which the compiled motion statechart "
            f"still reads through a memory view of the previous one. It was compiled "
            f"against {self.compiled_degrees_of_freedom} degrees of freedom and the "
            f"world now has {self.current_degrees_of_freedom}."
        )

    def suggest_correction(self) -> str:
        return (
            "Adding or removing a degree of freedom replaces the state array. Avoid "
            "such model changes while a motion is running, or re-compile afterwards. "
            "Re-parenting a branch preserves the degrees of freedom and is safe."
        )


@dataclass(kw_only=True)
class UnexpectedWorldEntityCountError(NodeInitializationError):
    """
    Raised when a node searches the world for entities and finds a different number than
    it can work with.
    """

    expected_count: int | str
    """
    The number of entities the node needs, either as a number or as a textual
    description of the accepted range.
    """

    actual_count: int
    """
    The number of matching entities that were found in the world.
    """

    entity_type: type | str | tuple[type, ...]
    """
    The type of entity that was searched for.
    """

    def error_message(self) -> str:
        return f"Expected {self.expected_count} entities of type {self.entity_type}, but found {self.actual_count}."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class EmptyGoalStateError(NodeInitializationError):
    """
    Raised when a node is given a goal state that names no degree of freedom.
    """

    def error_message(self) -> str:
        return "Goal state is empty."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class EmptyDegreesOfFreedomError(NodeInitializationError):
    """
    Raised when a node is explicitly given an empty list of degrees of freedom.
    """

    def error_message(self) -> str:
        return "Degrees of freedom list is empty."

    def suggest_correction(self) -> str:
        return "Pass at least one degree of freedom, or leave it None to use every active degree of freedom in the world."


@dataclass(kw_only=True)
class GoalPointsReferenceFrameMismatchError(NodeInitializationError):
    """
    Raised when the goal points of a node are expressed in more than one reference
    frame.
    """

    reference_frame_a: KinematicStructureEntity
    """
    The reference frame of the first goal point.
    """

    reference_frame_b: KinematicStructureEntity
    """
    The reference frame that differs from :attr:`reference_frame_a`.
    """

    def error_message(self) -> str:
        return f"All goal points must have the same reference frame, but got {self.reference_frame_a} and {self.reference_frame_b}."

    def suggest_correction(self) -> str:
        return "Make sure all goal points have the same reference frame."


@dataclass(kw_only=True)
class MissingErrorSignalError(NodeInitializationError):
    """
    Raised when a converging task builds artifacts that carry no error signal.
    """

    def error_message(self) -> str:
        return (
            f'Converging task "{self.node.unique_name}" built artifacts without an error '
            f"signal, so there is nothing to compare against its threshold."
        )

    def suggest_correction(self) -> str:
        return (
            "Set MotionNodeArtifacts.error in build_artifacts to the error the task's constraints "
            "drive to zero."
        )


@dataclass(kw_only=True)
class MissingFillLevelError(NodeInitializationError):
    """
    Raised when a task pours from a container that has no fill level to drain.
    """

    def error_message(self) -> str:
        return f'The container of node "{self.node.unique_name}" has no fill level.'

    def suggest_correction(self) -> str:
        return "Give the container a fill level via initialize_fill_level first."


@dataclass(kw_only=True)
class MissingSourceError(NodeInitializationError):
    """
    Raised when a task fills a receiver that no container pours into.
    """

    def error_message(self) -> str:
        return (
            f'No container pours into the receiver of node "{self.node.unique_name}".'
        )

    def suggest_correction(self) -> str:
        return "Let a source pour into the receiver via receive_outflow_from first."


@dataclass(kw_only=True)
class NonPositiveClearanceError(NodeInitializationError):
    """
    Raised when a rim-clearance band does not lie entirely above the receiver's rim.
    """

    minimum_clearance: float
    """
    The rejected clearance floor, in metres.
    """

    def error_message(self) -> str:
        return (
            f'minimum_clearance of node "{self.node.unique_name}" must be positive to '
            f"keep the rims apart, got {self.minimum_clearance}."
        )

    def suggest_correction(self) -> str:
        return "Choose a clearance floor above zero."


@dataclass(kw_only=True)
class NoProgressError(MotionStatechartError):
    """
    Raised when the watched tasks stopped approaching their goal for too long.
    """

    progress_monitor: StillProgressing
    """
    The monitor that detected the stall.
    """

    stalled_tasks: list[ConvergingTask] = field(default_factory=list)
    """
    The tasks that had stopped approaching their goal when the stall was detected.
    """

    def error_message(self) -> str:
        names = ", ".join(task.unique_name for task in self.stalled_tasks)
        return (
            f"{names or self.progress_monitor.monitored_node.unique_name} stopped "
            f"approaching a goal for {self.progress_monitor.timeout}."
        )

    def suggest_correction(self) -> str:
        return (
            "Check whether the goal is reachable, whether another task of equal or higher "
            "weight is opposing it, or whether the robot is at a joint limit."
        )


@dataclass(kw_only=True)
class ObjectNotHeldError(MotionStatechartError):
    """
    Raised when a gripper's fingertips closed nearly as far as they do with nothing
    between them, so the object they were to grasp is not between them: they missed it
    or it slipped out.
    """

    still_grasping: StillGrasping
    """
    The monitor that saw the fingertips close without the object.
    """

    fingertip_separation: float
    """
    How far apart the fingertips stood when the monitor saw it, in metres.
    """

    def error_message(self) -> str:
        monitor = self.still_grasping
        return (
            f"The fingertips of {monitor.two_finger_gripper.name} closed to "
            f"{self.fingertip_separation * 100:.1f} cm on an object "
            f"{monitor.object_width * 100:.1f} cm wide, near the "
            f"{monitor.empty_separation * 100:.1f} cm they close to with nothing "
            f"between them: they do not hold the object."
        )

    def suggest_correction(self) -> str:
        return (
            "Check whether the grasp missed the object, or whether the object is too "
            "heavy or too slippery for how hard the fingers squeeze it."
        )


@dataclass(kw_only=True)
class PositionLimitBlockedError(NoProgressError):
    """
    Raised when the watched tasks stopped approaching their goal while degrees of
    freedom lie at position limits that the tasks would have them move past.
    """

    blocked_position_limits: list[BlockedPositionLimit]
    """
    Every position limit blocking a stalled task, with the task it blocks.
    """

    def error_message(self) -> str:
        """
        Extends :meth:`NoProgressError.error_message` with the blocking limits.
        """
        blocked = "; ".join(
            f"{blocked_limit.task.unique_name} drives "
            f"{blocked_limit.degree_of_freedom.name} into its "
            f"{blocked_limit.side.name.lower()} position limit"
            for blocked_limit in self.blocked_position_limits
        )
        return f"{super().error_message()} Blocked: {blocked}."

    def suggest_correction(self) -> str:
        """
        Replaces the guesses of :meth:`NoProgressError.suggest_correction` with a
        correction for the limits known to block the motion.
        """
        return (
            "The goal lies beyond what these joints can reach from this configuration. "
            "Move the robot so that the motion does not need to drive them past their "
            "limits, for example by moving its base, or turn a joint whose range spans "
            "more than a full turn a full turn away from the limit it lies at."
        )


@dataclass(kw_only=True)
class InvalidConstraintExpressionShapeError(MotionStatechartError):
    """
    Raised when a constraint expression is not a scalar.
    """

    actual_shape: list[int]
    """
    The shape of the offending expression.
    """

    def error_message(self) -> str:
        shape_str = " ".join(map(str, self.actual_shape))
        return f"Constraint expression must have shape (1, 1), has ({shape_str})."

    def suggest_correction(self) -> str:
        return "Ensure the expression evaluates to a (1, 1) scalar."


@dataclass(kw_only=True)
class UnknownGriplinkActionError(MotionStatechartError):
    """
    Raised when a griplink action server task is built for a griplink action it does not
    build goals for.
    """

    message_type: type
    """
    The griplink action the task was built with.
    """

    def error_message(self) -> str:
        return f'Cannot build a goal for the griplink action "{self.message_type.__name__}".'

    def suggest_correction(self) -> str:
        return "Build the task with Grip, Release, Flexgrip or Flexrelease."


@dataclass(kw_only=True)
class NoGriplinkEndpoint(MotionStatechartError):
    """
    Raised when a gripper state has no griplink action server endpoint to command it on.
    """

    end_effector: EndEffector
    """
    The gripper whose state is to be commanded.
    """

    state_type: GripperState
    """
    The gripper state no griplink endpoint serves.
    """

    def error_message(self) -> str:
        return (
            f"The gripper '{self.end_effector.name}' has no griplink endpoint to "
            f"command the state {self.state_type.name}."
        )

    def suggest_correction(self) -> str:
        return (
            "Command a gripper state the gripper declares an endpoint for, or add an "
            "endpoint for this gripper and state."
        )


@dataclass(kw_only=True)
class GriplinkParameterOutOfRangeError(MotionStatechartError):
    """
    Raised when a griplink parameter lies outside the interval the gripper accepts.
    """

    parameter_name: str
    """
    The name of the offending parameter.
    """

    value: float
    """
    The value the parameter was given.
    """

    lower_bound: float
    """
    The smallest value the gripper accepts.
    """

    upper_bound: float
    """
    The largest value the gripper accepts.
    """

    def error_message(self) -> str:
        return (
            f"Griplink parameter {self.parameter_name} is {self.value}, outside the "
            f"valid interval [{self.lower_bound}..{self.upper_bound}]."
        )

    def suggest_correction(self) -> str:
        return f"Choose a {self.parameter_name} within the valid interval."


@dataclass(kw_only=True)
class ActionClientTypeMismatchError(MotionStatechartError):
    """
    Raised when an action topic is requested with a different message type than the one
    its cached action client was created with.
    """

    action_topic: str
    """
    The action topic that was requested with two different message types.
    """

    existing_message_type: type
    """
    The message type the cached action client for this topic was created with.
    """

    requested_message_type: type
    """
    The message type that was requested for this topic instead.
    """

    def error_message(self) -> str:
        return (
            f'Action topic "{self.action_topic}" was already used with message type '
            f'"{self.existing_message_type.__name__}", but is now requested with '
            f'"{self.requested_message_type.__name__}".'
        )

    def suggest_correction(self) -> str:
        return "Use a unique action_topic per message type."


@dataclass(kw_only=True)
class RobotWithoutMobileBaseError(MotionStatechartError):
    """
    Raised when a goal is to drive the mobile base of a robot that has none.
    """

    robot: AbstractRobot
    """
    The robot without a mobile base.
    """

    def error_message(self) -> str:
        return f"{self.robot.name} has no mobile base to drive."

    def suggest_correction(self) -> str:
        return "Move the base of this robot with a goal that needs no mobile base."


@dataclass(kw_only=True)
class MarkerPublishingThreadEndedError(DataclassException):
    """
    Raised when markers are submitted for publishing after the thread publishing them
    ended because publishing raised; the exception it raised is the cause.
    """

    def error_message(self) -> str:
        return (
            "The thread publishing the debug markers ended, so no submitted marker "
            "would ever be published."
        )

    def suggest_correction(self) -> str:
        return (
            "Read the cause of this error, often a ROS node that was destroyed while "
            "it still published. Publishing starts again with the next compiled "
            "statechart."
        )
