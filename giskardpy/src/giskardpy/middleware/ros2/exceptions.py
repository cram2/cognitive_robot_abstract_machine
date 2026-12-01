"""
Exceptions raised while executing a trajectory on a robot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

from giskardpy.exceptions import (
    GiskardException,
    SetupException,
)
from krrood_synchronization.exceptions import DivergedFromPublisherError
from krrood_synchronization.messages import Sender
from semantic_digital_twin.world_description.connections import WheeledDrive


@dataclass(kw_only=True)
class UnknownMinimumVelocityJointError(SetupException):
    """
    Raised when a minimum velocity override names a joint that is not commanded.
    """

    joint_name: str
    """
    The joint the override was written for.
    """

    commanded_joint_names: list[str]
    """
    The joints the publisher actually commands.
    """

    def error_message(self) -> str:
        return (
            f'The minimum velocity override for "{self.joint_name}" applies to no '
            f"commanded joint."
        )

    def suggest_correction(self) -> str:
        return f"Use one of {sorted(self.commanded_joint_names)}."


@dataclass(kw_only=True)
class ControllersNotLoadedError(SetupException):
    """
    Raised when controllers Giskard was told to use are not loaded by their controller
    manager.
    """

    controller_manager_name: str
    """
    The controller manager that was asked.
    """

    missing_controllers: list[str]
    """
    The requested controllers the manager does not report.
    """

    def error_message(self) -> str:
        return (
            f'The controller manager "{self.controller_manager_name}" has not loaded '
            f"the controllers {self.missing_controllers}."
        )

    def suggest_correction(self) -> str:
        return "Load the controllers or remove them from the whitelist."


@dataclass(kw_only=True)
class ControllersNotActiveError(SetupException):
    """
    Raised when controllers Giskard was told to use are loaded by their controller
    manager but do not run.
    """

    controller_manager_name: str
    """
    The controller manager that was asked.
    """

    inactive_controllers: list[str]
    """
    The requested controllers the manager reports in another state than active.
    """

    def error_message(self) -> str:
        return (
            f"The controllers {self.inactive_controllers} of the controller manager "
            f'"{self.controller_manager_name}" are not active.'
        )

    def suggest_correction(self) -> str:
        return "Activate the controllers or remove them from the whitelist."


@dataclass(kw_only=True)
class NoUniqueDriveError(SetupException):
    """
    Raised when Giskard is told to command the drive of a world without being told which
    drive, and the world does not hold exactly one.
    """

    drives: list[WheeledDrive]
    """
    The drives the world holds.
    """

    def error_message(self) -> str:
        return (
            f"Expected exactly one drive to command, but the world holds "
            f"{[str(drive.name) for drive in self.drives]}."
        )

    def suggest_correction(self) -> str:
        return "Name the drive to command."


@dataclass(kw_only=True)
class ExecutionException(GiskardException):
    """
    Base class for errors that occur while executing a trajectory.
    """


@dataclass(kw_only=True)
class InterruptedExecutionException(ExecutionException):
    """
    Ends a goal because of something outside Giskard, such as a cancellation, a lost
    client or a missing world update, rather than because of a fault in Giskard.
    """

    print_stack_trace: bool = field(default=False, kw_only=True)
    """
    Off, because the interruption is an expected outcome that its message explains.
    """


@dataclass(kw_only=True)
class NoActiveGoalToCancelError(ExecutionException):
    """
    Raised when a goal cancellation is requested but no goal is active.
    """

    def error_message(self) -> str:
        return "Can't cancel goals, because there is no active one."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class ExecutionCanceledException(InterruptedExecutionException):
    """
    Raised when the execution of a goal is canceled.
    """

    action_server_name: str
    """
    The name of the action server whose goal was canceled.
    """

    goal_id: int
    """
    The id of the canceled goal.
    """

    def error_message(self) -> str:
        return f"'{self.action_server_name}' goal #{self.goal_id} canceled"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class ClientDisconnectedError(InterruptedExecutionException):
    """
    Raised when the client that sent the running goal disconnected.

    Nobody is waiting for the motion any more, so it is stopped instead of being run to
    its end.
    """

    client: Sender
    """
    The client that sent the goal and is now gone.
    """

    def error_message(self) -> str:
        return (
            f"The client '{self.client.node_name}' (process {self.client.process_id}) "
            f"that sent this goal is gone."
        )

    def suggest_correction(self) -> str:
        return "Restart the client and send the goal again."


@dataclass(kw_only=True)
class NoWatchedClientError(GiskardException):
    """
    Raised when a presence check is asked about a client while it watches none.
    """

    check_type: type
    """
    The check that was asked.
    """

    def error_message(self) -> str:
        return f"'{self.check_type.__name__}' is not watching a client."

    def suggest_correction(self) -> str:
        return "Only ask a check about a client that it started watching."


@dataclass(kw_only=True)
class WorldModelModifiedDuringMotionError(InterruptedExecutionException):
    """
    Raised when another process modified the world model while a motion was running.

    The motion statechart and the quadratic program are compiled against the structure
    of the world, so the modification cannot be applied under a running motion. The
    motion is terminated instead and the modification is applied once Giskard is idle
    again.
    """

    def error_message(self) -> str:
        return "The world model was modified by another process during the motion."

    def suggest_correction(self) -> str:
        return "Send the goal again; the modification is applied by then."


@dataclass(kw_only=True)
class RequiredWorldUpdateNotReceivedError(InterruptedExecutionException):
    """
    Raised when a goal names a change of the client's world that never arrived.

    The goal refers to a world the client already changed, so executing it against the
    world Giskard has would act on something else than what was asked for.
    """

    publisher_name: str
    """
    The node whose change was waited for.
    """

    current_sequence_number: int
    """
    The position in the stream that we have.
    """

    awaited_sequence_number: int
    """
    The position in that node's stream that was waited for.
    """

    timeout: float
    """
    Seconds that were spent waiting.
    """

    def error_message(self) -> str:
        return (
            f"Update #{self.awaited_sequence_number} of '{self.publisher_name}' did not "
            f"arrive within {self.timeout}s. Current update is #{self.current_sequence_number}."
        )

    def suggest_correction(self) -> str:
        return (
            "Check that the world of the client is still connected to the world sync "
            "topic, then send the goal again."
        )


@dataclass(kw_only=True)
class RequiredWorldUpdateNotAppliedError(InterruptedExecutionException):
    """
    Raised when a goal names a change of the client's world, and an update of the client
    could not be applied to Giskard's world, which may differ from it since.
    """

    publisher_name: str
    """
    The node whose change was waited for.
    """

    failed_sequence_number: int
    """
    The position in that node's stream of the update that could not be applied.
    """

    awaited_sequence_number: int
    """
    The position in that node's stream that was waited for.
    """

    def error_message(self) -> str:
        return (
            f"Update #{self.failed_sequence_number} of '{self.publisher_name}' could "
            f"not be applied to Giskard's world, so update "
            f"#{self.awaited_sequence_number} the goal requires cannot be relied on."
        )

    def suggest_correction(self) -> str:
        return (
            "Make Giskard's world equal to the client's again, for example by "
            "reloading it, then send the goal again."
        )


@dataclass(kw_only=True)
class GiskardWorldUpdateNotReceivedError(InterruptedExecutionException):
    """
    Raised when the changes Giskard made during a goal never reached the client.

    Reading the world of the client after such a goal would show a world that Giskard
    has already moved on from.
    """

    awaited_sequence_number: int
    """
    The position in Giskard's stream that was waited for.
    """

    timeout: timedelta
    """
    The time that was spent waiting.
    """

    def error_message(self) -> str:
        return (
            f"Update #{self.awaited_sequence_number} of Giskard did not arrive within "
            f"{self.timeout.total_seconds()}s."
        )

    def suggest_correction(self) -> str:
        return "Check that this world is still connected to the world sync topic."


@dataclass(kw_only=True)
class GiskardStatechartUpdateNotReceivedError(InterruptedExecutionException):
    """
    Raised when the client's copy of the motion statechart of a goal did not catch up
    with the updates Giskard published, so its states are not the final ones.
    """

    awaited_sequence_number: int
    """
    The position in the stream of Giskard's statechart that was waited for.
    """

    timeout: timedelta
    """
    The time that was spent waiting.
    """

    divergence: DivergedFromPublisherError | None = None
    """
    The update that could not be applied to the copy, or ``None`` if every update that
    arrived was applied.
    """

    def error_message(self) -> str:
        if self.divergence is not None:
            return (
                f"The statechart of the client stopped following Giskard before update "
                f"#{self.awaited_sequence_number}: {self.divergence.error_message()}"
            )
        return (
            f"Update #{self.awaited_sequence_number} of Giskard's statechart did not "
            f"arrive within {self.timeout.total_seconds()}s."
        )

    def suggest_correction(self) -> str:
        return (
            "Check that this client is still connected to the statechart update topic, "
            "and that its statechart is the one it sent as the goal."
        )


@dataclass(kw_only=True)
class ExecutionAbortedException(ExecutionException):
    """
    Raised when the execution is aborted by Giskard.
    """

    def error_message(self) -> str:
        return "Execution aborted by Giskard."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class GoalRequestNotAnsweredError(ExecutionException):
    """
    Raised when no action server answered a goal request in time.

    A server whose node is no longer spun still advertises its action, so a client can
    find it and send its goal there, where nobody will ever accept or reject it.
    """

    action_name: str
    """
    The action the goal was sent to.
    """

    timeout: timedelta
    """
    How long the client waited for the answer.
    """

    def error_message(self) -> str:
        return (
            f"No server of '{self.action_name}' accepted or rejected the goal within "
            f"{self.timeout.total_seconds()}s."
        )

    def suggest_correction(self) -> str:
        return (
            f"Check that exactly one running server offers '{self.action_name}', for "
            f"example with 'ros2 action info', then send the goal again."
        )


@dataclass(kw_only=True)
class ActionClientClosedError(ExecutionException):
    """
    Raised when a goal is sent through an action client that was closed.
    """

    action_name: str
    """
    The action the closed client was built for.
    """

    def error_message(self) -> str:
        return f"The client of '{self.action_name}' was closed and sends no more goals."

    def suggest_correction(self) -> str:
        return "Build a new client for the action and send the goal through it."


@dataclass(kw_only=True)
class UnexpectedGoalStatusError(ExecutionException):
    """
    Raised when a goal ends in a status that a finished goal cannot have.
    """

    action_name: str
    """
    The action the goal was sent to.
    """

    status: int
    """
    The :class:`action_msgs.msg.GoalStatus` the goal reported.
    """

    def error_message(self) -> str:
        return f"A goal of '{self.action_name}' ended with status {self.status}."

    def suggest_correction(self) -> str:
        return "Report this to the maintainers of the action server."


@dataclass(kw_only=True)
class UnserializableGoalError(ExecutionException):
    """
    Stands in for the error a goal failed with when that error could not be serialized,
    so that the client still learns what went wrong.
    """

    error_class_name: str
    """
    The fully qualified name of the class of the error the goal failed with.
    """

    message: str
    """
    The message of the error the goal failed with.
    """

    def error_message(self) -> str:
        return f"Goal failed with '{self.error_class_name}': {self.message}"

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class StatechartOutOfStepError(ExecutionException):
    """
    Raised when a client sends a child for a statechart that holds other nodes than the
    client's copy of it.
    """

    node_count: int
    """
    How many nodes the running statechart holds.
    """

    first_sent_node_index: int
    """
    The index the client gave the first node it sent.
    """

    def error_message(self) -> str:
        return (
            f"The client sent nodes from index {self.first_sent_node_index} on, but the "
            f"running statechart holds {self.node_count}."
        )

    def suggest_correction(self) -> str:
        return "Send children only for the goal the client's statechart was sent as."


@dataclass(kw_only=True)
class StatechartNotEndedByResultError(ExecutionException):
    """
    Raised when the result of a goal that succeeded leaves the client's statechart in a
    state that has not ended.
    """

    def error_message(self) -> str:
        return "The result of the finished goal does not end the client's statechart."

    def suggest_correction(self) -> str:
        return (
            "Check that the statechart Giskard ran holds the same nodes as the "
            "client's copy of it."
        )


@dataclass(kw_only=True)
class MotionServerThreadStillRunningError(GiskardException):
    """
    Raised when a motion server's background thread does not stop in time.
    """

    timeout: float
    """
    Seconds :meth:`~giskardpy.middleware.ros2.motion_server.MotionServer.stop` waited
    before giving up on the thread.
    """

    def error_message(self) -> str:
        return (
            f"The motion server's background thread did not stop within "
            f"{self.timeout} seconds."
        )

    def suggest_correction(self) -> str:
        return "Check whether a goal is stuck or the idle loop is blocked."
