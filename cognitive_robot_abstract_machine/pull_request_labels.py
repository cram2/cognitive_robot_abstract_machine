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

    PACKAGES = "packages"
    """
    The table of every package that has a label.
    """

    TOPICS = "topics"
    """
    The table of every topic across packages that has a label.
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

    def longest_matching_pattern_length(self, *, path: str) -> int:
        """
        :return: The length of the longest of the patterns that match the path, which
            grows with how specifically the framework claims it; zero when the path does
            not belong to the framework.
        """
        return max(
            (
                len(pattern)
                for pattern in self.path_patterns
                if fnmatchcase(path, pattern)
            ),
            default=0,
        )


@dataclass(kw_only=True, frozen=True)
class FrameworkLabels:
    """
    The frameworks that have a label, and how many of their labels a pull request
    carries at most.
    """

    packages: tuple[Framework, ...]
    """
    Every package that has a label. A file belongs to at most one of them, the one
    whose pattern matches it most specifically, so a package nested in another claims
    its own files.
    """

    topics: tuple[Framework, ...]
    """
    Every topic across packages that has a label. A file belongs to every topic that
    matches it, besides its package.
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
        frameworks = {
            key: tuple(
                Framework(
                    label=framework[FrameworkLabelsKey.LABEL],
                    path_patterns=tuple(framework[FrameworkLabelsKey.PATH_PATTERNS]),
                )
                for framework in declaration[key]
            )
            for key in (FrameworkLabelsKey.PACKAGES, FrameworkLabelsKey.TOPICS)
        }
        return cls(
            packages=frameworks[FrameworkLabelsKey.PACKAGES],
            topics=frameworks[FrameworkLabelsKey.TOPICS],
            maximum_label_count=declaration[FrameworkLabelsKey.MAXIMUM_LABEL_COUNT],
        )

    @property
    def frameworks(self) -> tuple[Framework, ...]:
        """
        Every package, then every topic; the earlier one wins a tie in relevance.
        """
        return self.packages + self.topics

    @property
    def labels(self) -> set[str]:
        """
        The label of every framework.
        """
        return {framework.label for framework in self.frameworks}

    def frameworks_containing(self, *, path: str) -> list[Framework]:
        """
        :return: The package the file at the path belongs to, if any, followed by every
            topic it belongs to.
        """
        pattern_lengths = {
            package.label: package.longest_matching_pattern_length(path=path)
            for package in self.packages
        }
        matching_packages = [
            package for package in self.packages if pattern_lengths[package.label] > 0
        ]
        matching_topics = [
            topic
            for topic in self.topics
            if topic.longest_matching_pattern_length(path=path) > 0
        ]
        if not matching_packages:
            return matching_topics
        owner = max(
            matching_packages, key=lambda package: pattern_lengths[package.label]
        )
        return [owner, *matching_topics]

    def most_relevant_labels(self, *, changed_files: list[ChangedFile]) -> list[str]:
        """
        :return: The labels of the frameworks the files change the most lines in, at
            most :attr:`maximum_label_count` of them, the most changed first. A file that
            changes no line, such as a binary file, still counts as one line.
        """
        changed_line_counts = {framework.label: 0 for framework in self.frameworks}
        for changed_file in changed_files:
            for framework in self.frameworks_containing(path=changed_file.path):
                changed_line_counts[framework.label] += max(
                    changed_file.changed_line_count, 1
                )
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
