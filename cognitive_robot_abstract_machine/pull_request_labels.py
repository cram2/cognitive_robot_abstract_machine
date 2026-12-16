"""
The framework labels of pull requests on this repository, chosen from the files a pull
request changes.
"""

from __future__ import annotations

import json
import subprocess
import tomllib
from dataclasses import dataclass
from enum import StrEnum
from fnmatch import fnmatchcase

from typing_extensions import Any

# %% configuration keys


class FrameworkLabelsKey(StrEnum):
    """
    A key of the file that declares the framework labels.
    """

    MAXIMUM_LABEL_COUNT = "maximum_label_count"
    """
    The most framework labels a pull request carries.
    """

    FRAMEWORKS = "frameworks"
    """
    The table of every framework that has a label.
    """

    LABEL = "label"
    """
    The text of a framework's label.
    """

    PATH_PATTERNS = "path_patterns"
    """
    The patterns of the paths that belong to a framework.
    """


class ChangedFileKey(StrEnum):
    """
    A key of a file in the GitHub API's list of the files a pull request changes.
    """

    PATH = "filename"
    """
    The path of the file, relative to the repository's root.
    """

    CHANGED_LINE_COUNT = "changes"
    """
    The number of lines added plus the number of lines deleted.
    """


# %% changed files


@dataclass(kw_only=True, frozen=True)
class ChangedFile:
    """
    A file a pull request changes.
    """

    path: str
    """
    The path of the file, relative to the repository's root.
    """

    changed_line_count: int
    """
    The number of lines added plus the number of lines deleted; zero for a binary file
    or a pure rename.
    """

    @classmethod
    def from_json(cls, *, data: dict[str, Any]) -> ChangedFile:
        """
        :param data: One entry of the GitHub API's list of a pull request's files.
        :return: The changed file it describes.
        """
        return cls(
            path=data[ChangedFileKey.PATH],
            changed_line_count=data[ChangedFileKey.CHANGED_LINE_COUNT],
        )


# %% frameworks


@dataclass(kw_only=True, frozen=True)
class Framework:
    """
    A part of the repository that maintainers follow under a label of its own.
    """

    label: str
    """
    The text of the label pull requests on this framework carry.
    """

    path_patterns: tuple[str, ...]
    """
    The :func:`fnmatch.fnmatchcase` patterns of the paths that belong to the framework.
    """

    def contains(self, *, path: str) -> bool:
        """
        :return: Whether the file at the path belongs to this framework.
        """
        return any(fnmatchcase(path, pattern) for pattern in self.path_patterns)

    def changed_line_count(self, *, changed_files: list[ChangedFile]) -> int:
        """
        :return: How much of this framework the files change; a file of it that changes
            no line, such as a binary file, still counts as one line.
        """
        return sum(
            max(changed_file.changed_line_count, 1)
            for changed_file in changed_files
            if self.contains(path=changed_file.path)
        )


@dataclass(kw_only=True, frozen=True)
class FrameworkLabels:
    """
    The frameworks that have a label, and how many of their labels a pull request
    carries at most.
    """

    frameworks: tuple[Framework, ...]
    """
    Every framework that has a label; the earlier one wins a tie.
    """

    maximum_label_count: int
    """
    The most framework labels a pull request carries.
    """

    @classmethod
    def from_toml(cls, *, text: str) -> FrameworkLabels:
        """
        :param text: The content of the file that declares the framework labels.
        :return: The framework labels it declares.
        """
        declaration = tomllib.loads(text)
        return cls(
            frameworks=tuple(
                Framework(
                    label=framework[FrameworkLabelsKey.LABEL],
                    path_patterns=tuple(framework[FrameworkLabelsKey.PATH_PATTERNS]),
                )
                for framework in declaration[FrameworkLabelsKey.FRAMEWORKS]
            ),
            maximum_label_count=declaration[FrameworkLabelsKey.MAXIMUM_LABEL_COUNT],
        )

    @property
    def labels(self) -> set[str]:
        """
        The label of every framework.
        """
        return {framework.label for framework in self.frameworks}

    def most_relevant_labels(self, *, changed_files: list[ChangedFile]) -> list[str]:
        """
        :return: The labels of the frameworks the files change the most lines in, at
            most :attr:`maximum_label_count` of them, the most changed first.
        """
        changed_line_counts = {
            framework.label: framework.changed_line_count(changed_files=changed_files)
            for framework in self.frameworks
        }
        changed_labels = [
            label for label, line_count in changed_line_counts.items() if line_count > 0
        ]
        changed_labels.sort(key=lambda label: changed_line_counts[label], reverse=True)
        return changed_labels[: self.maximum_label_count]

    def label_change(
        self, *, current_labels: set[str], changed_files: list[ChangedFile]
    ) -> LabelChange:
        """
        :param current_labels: Every label the pull request carries now.
        :return: How the pull request's labels change so that its framework labels are
            the most relevant ones; its other labels stay as they are.
        """
        wanted_labels = set(self.most_relevant_labels(changed_files=changed_files))
        current_framework_labels = current_labels & self.labels
        return LabelChange(
            added_labels=wanted_labels - current_framework_labels,
            removed_labels=current_framework_labels - wanted_labels,
        )


# %% label changes


@dataclass(kw_only=True, frozen=True)
class LabelChange:
    """
    The labels to add to and remove from a pull request.
    """

    added_labels: set[str]
    """
    The labels the pull request gets.
    """

    removed_labels: set[str]
    """
    The labels the pull request loses.
    """

    @property
    def is_empty(self) -> bool:
        """
        Whether the change neither adds nor removes a label.
        """
        return not self.added_labels and not self.removed_labels


# %% pull requests


@dataclass(kw_only=True, frozen=True)
class PullRequest:
    """
    A pull request on GitHub, read and labelled through the ``gh`` command line tool.
    """

    repository: str
    """
    The repository the pull request is opened on, as ``owner/name``.
    """

    number: int
    """
    The number of the pull request in its repository.
    """

    def changed_files(self) -> list[ChangedFile]:
        """
        :return: Every file the pull request changes.
        """
        output = self._run_gh(
            arguments=[
                "api",
                "--paginate",
                f"repos/{self.repository}/pulls/{self.number}/files",
                "--jq",
                ".[]",
            ]
        )
        return [
            ChangedFile.from_json(data=json.loads(line)) for line in output.splitlines()
        ]

    def label_names(self) -> set[str]:
        """
        :return: Every label the pull request carries.
        """
        output = self._run_gh(
            arguments=[
                "pr",
                "view",
                str(self.number),
                "--repo",
                self.repository,
                "--json",
                "labels",
                "--jq",
                ".labels[].name",
            ]
        )
        return set(output.splitlines())

    def apply(self, *, label_change: LabelChange) -> None:
        """
        Add and remove the labels the change names.
        """
        if label_change.is_empty:
            return
        arguments = ["pr", "edit", str(self.number), "--repo", self.repository]
        for label in sorted(label_change.added_labels):
            arguments += ["--add-label", label]
        for label in sorted(label_change.removed_labels):
            arguments += ["--remove-label", label]
        self._run_gh(arguments=arguments)

    def _run_gh(self, *, arguments: list[str]) -> str:
        """
        :return: What ``gh`` writes to the standard output when run with the arguments.
        """
        return subprocess.run(
            ["gh", *arguments], capture_output=True, text=True, check=True
        ).stdout
