"""
Errors raised while working with the repository checkout itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from krrood.exceptions import DataclassException


@dataclass(kw_only=True)
class MissingORMGeneratorError(DataclassException, FileNotFoundError):
    """
    Raised when the script that generates a package's ORM interface is not there.
    """

    package_name: str
    """
    Name of the package whose generator is missing.
    """

    path: Path
    """
    Where the generator was looked for.
    """

    def error_message(self) -> str:
        return f"{self.package_name} has no ORM interface generator at {self.path}."

    def suggest_correction(self) -> str:
        return (
            "Check that this is a complete checkout of the repository and that the "
            "package still generates its ORM interface."
        )


@dataclass(kw_only=True)
class OrmGenerationFailedError(DataclassException, RuntimeError):
    """
    Raised when a package's ORM interface generator exits without having built it.
    """

    package_name: str
    """
    Name of the package whose generator failed.
    """

    output: str
    """
    What the generator wrote before it gave up, empty when it wrote straight to the
    terminal rather than into this report.
    """

    def error_message(self) -> str:
        report = f"Generating the ORM interface of {self.package_name} failed."
        if not self.output:
            return report
        return f"{report} It wrote:\n{self.output}"

    def suggest_correction(self) -> str:
        return (
            "Run the generation again with --debug to follow what the generator does."
        )


@dataclass(kw_only=True)
class MissingORMBuildChoiceError(DataclassException, ValueError):
    """
    Raised when a test run names the option that says when to build the ORM interfaces
    without saying which choice it means.
    """

    option: str
    """
    The option that was left without a choice.
    """

    choices: tuple[str, ...]
    """
    The choices it accepts.
    """

    def error_message(self) -> str:
        return f"{self.option} says nothing about when to build the ORM interfaces."

    def suggest_correction(self) -> str:
        return f"Follow it with one of {', '.join(self.choices)}."


@dataclass(kw_only=True)
class UnknownORMBuildChoiceError(DataclassException, ValueError):
    """
    Raised when a test run says to build the ORM interfaces at a time that does not
    exist.
    """

    source: str
    """
    Where the choice was read, such as the option or the environment variable stating
    it.
    """

    choice: str
    """
    What it said, which names no time to build at.
    """

    choices: tuple[str, ...]
    """
    The choices it accepts.
    """

    def error_message(self) -> str:
        return (
            f"{self.source} says to build the ORM interfaces '{self.choice}', which is "
            f"no time to build at."
        )

    def suggest_correction(self) -> str:
        return f"State one of {', '.join(self.choices)}."


@dataclass(kw_only=True)
class UnknownOrmPackageError(DataclassException, KeyError):
    """
    Raised when the ORM interfaces of a package are asked for, but no interface of the
    workspace belongs to it.
    """

    package_name: str
    """
    Name of the package asked for.
    """

    known_package_names: tuple[str, ...]
    """
    Names of the packages the workspace holds an interface of.
    """

    def error_message(self) -> str:
        return f"{self.package_name} generates no ORM interface of this workspace."

    def suggest_correction(self) -> str:
        return f"Name one of {', '.join(self.known_package_names)}."


@dataclass(kw_only=True)
class UnorderableOrmInterfacesError(DataclassException):
    """
    Raised when ORM interfaces build on each other in a cycle, or on an interface their
    workspace lacks, so no order builds each after the ones it builds on.
    """

    package_names: tuple[str, ...]
    """
    Names of the packages whose interfaces could not be placed in the build order.
    """

    def error_message(self) -> str:
        return (
            f"The ORM interfaces of {', '.join(self.package_names)} build on each other "
            f"in a cycle, or on an interface outside the workspace."
        )

    def suggest_correction(self) -> str:
        return (
            "Make each generator import only the interfaces of packages in the "
            "workspace, and none that builds on it."
        )


@dataclass(kw_only=True)
class NoFreeRosDomainError(DataclassException, RuntimeError):
    """
    Raised when a test process finds every ROS domain id of its range held by other
    processes.
    """

    lowest: int
    """
    The lowest domain id of the range.
    """

    highest: int
    """
    The highest domain id of the range.
    """

    lock_directory: Path
    """
    Where the lock files of the held domain ids are.
    """

    def error_message(self) -> str:
        return (
            f"Other processes hold every ROS domain id from {self.lowest} to "
            f"{self.highest}, according to the lock files in {self.lock_directory}."
        )

    def suggest_correction(self) -> str:
        return (
            "Wait for other test runs to finish, run with fewer xdist workers, or widen "
            "the range of domain ids."
        )
