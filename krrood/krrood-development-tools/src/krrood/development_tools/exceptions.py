"""
Exceptions raised by the development tools.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from krrood.exceptions import DataclassException
from typing_extensions import Any


@dataclass(kw_only=True)
class FormatterNotInstalled(DataclassException):
    """
    Raised when a formatting tool the formatter runs is not installed for the running
    interpreter.
    """

    tool_module: str
    """
    The module the missing tool runs under.
    """

    def error_message(self) -> str:
        return f"The formatting tool `{self.tool_module}` is not installed."

    def suggest_correction(self) -> str:
        return 'Install the formatting tools with `pip install "krrood[development-tools]"`.'


@dataclass(kw_only=True)
class GitCommandFailed(DataclassException):
    """
    Raised when a git command the development tools depend on exits with an error.
    """

    arguments: tuple[str, ...]
    """
    The git subcommand and its arguments, as invoked.
    """

    standard_error: str
    """
    What git printed to its error stream.
    """

    def error_message(self) -> str:
        return f"`git {' '.join(self.arguments)}` failed: {self.standard_error.strip()}"

    def suggest_correction(self) -> str:
        return "Run the command from inside a git repository."


@dataclass(kw_only=True)
class RuffCheckFailed(DataclassException):
    """
    Raised when ruff exits with an error instead of reporting what it found in a file.
    """

    path: Path
    """
    The file ruff was asked to check.
    """

    standard_error: str
    """
    What ruff printed to its error stream.
    """

    def error_message(self) -> str:
        return f"ruff failed to check {self.path}: {self.standard_error.strip()}"

    def suggest_correction(self) -> str:
        return 'Install the ruff version krrood pins with `pip install "krrood[development-tools]"`.'


@dataclass(kw_only=True)
class UnknownContinuousIntegrationLibraryError(DataclassException, ValueError):
    """
    Raised when a CI job layout names a library the repository has no tests of.
    """

    section: str
    """
    The shared job or the table of the layout that names the library.
    """

    library_names: tuple[str, ...]
    """
    The libraries it names that have no tests.
    """

    known_library_names: tuple[str, ...]
    """
    The libraries the repository has tests of.
    """

    def error_message(self) -> str:
        return (
            f"{self.section} of the CI job layout names "
            f"{', '.join(self.library_names)}, which the repository has no tests of."
        )

    def suggest_correction(self) -> str:
        return f"Name only libraries with tests: {', '.join(self.known_library_names)}."


@dataclass(kw_only=True)
class CheckSettingIsNoListOfTexts(DataclassException, TypeError):
    """
    Raised when a setting in ``[tool.krrood.check]`` holds anything but a list of texts,
    such as a single text.
    """

    setting: str
    """
    The key of the setting.
    """

    value: Any
    """
    What it holds.
    """

    def error_message(self) -> str:
        return (
            f"`{self.setting}` in `[tool.krrood.check]` is no list of strings: "
            f"{self.value!r}."
        )

    def suggest_correction(self) -> str:
        return f'Write a list, even for one entry: `{self.setting} = ["..."]`.'


@dataclass(kw_only=True)
class UnknownDisabledRules(DataclassException, ValueError):
    """
    Raised when a repository disables rules that do not exist or that no checker
    enforces.
    """

    unknown_names: tuple[str, ...]
    """
    The names it lists that belong to no checked rule.
    """

    checked_names: tuple[str, ...]
    """
    The names of the rules it can disable.
    """

    def error_message(self) -> str:
        return (
            "`disabled-rules` in `[tool.krrood.check]` names no rule that "
            f"`krrood check` enforces: {', '.join(self.unknown_names)}."
        )

    def suggest_correction(self) -> str:
        return f"Name only checked rules: {', '.join(self.checked_names)}."
