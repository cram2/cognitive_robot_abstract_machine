"""
Exceptions raised while executing a trajectory on a robot.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from giskardpy.exceptions import (
    GiskardException,
    SetupException,
)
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
    Ends a run because of something outside Giskard, such as a change of the world by
    another process or a missing world update, rather than because of a fault in
    Giskard.
    """

    print_stack_trace: bool = field(default=False, kw_only=True)
    """
    Off, because the interruption is an expected outcome that its message explains.
    """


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
        return "Run the statechart again; the modification is applied by then."


@dataclass(kw_only=True)
class RequiredWorldUpdateNotReceivedError(InterruptedExecutionException):
    """
    Raised when an offered statechart builds on a change of a peer's world that never
    arrived.

    The statechart refers to a world the peer already changed, so running it against the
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
            "Check that the world of the peer is still connected to the world sync "
            "topic, then run the statechart again."
        )


@dataclass(kw_only=True)
class RequiredWorldUpdateNotAppliedError(InterruptedExecutionException):
    """
    Raised when an offered statechart builds on a change of a peer's world, and an
    update of that peer could not be applied to Giskard's world, which may differ from
    it since.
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
            f"#{self.awaited_sequence_number} the statechart requires cannot be relied "
            f"on."
        )

    def suggest_correction(self) -> str:
        return (
            "Make Giskard's world equal to the peer's again, for example by "
            "reloading it, then run the statechart again."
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
        return "Check whether a run is stuck or the idle loop is blocked."
