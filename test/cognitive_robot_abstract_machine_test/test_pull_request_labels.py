"""
Tests that a pull request gets the labels of the frameworks its change matters most to.
"""

from __future__ import annotations

import subprocess
from fnmatch import fnmatchcase

import pytest

from cognitive_robot_abstract_machine.orm_interfaces import REPOSITORY_ROOT
from cognitive_robot_abstract_machine.pull_request_labels import (
    ChangedFile,
    ChangedFileKey,
    Framework,
    FrameworkLabels,
    LabelChange,
    PullRequest,
)
from cognitive_robot_abstract_machine.repository_files import RepositoryFile

# %% fixtures


@pytest.fixture
def framework_labels() -> FrameworkLabels:
    """
    Three packages, one nested in another, and a topic, of which a pull request carries
    at most two labels.
    """
    return FrameworkLabels(
        packages=(
            Framework(label="Planner", path_patterns=("planner/*",)),
            Framework(label="World", path_patterns=("world/*", "test/world_test/*")),
            Framework(label="Kinematics", path_patterns=("world/kinematics/*",)),
        ),
        topics=(Framework(label="Physics", path_patterns=("*physics*",)),),
        maximum_label_count=2,
    )


@pytest.fixture
def repository_framework_labels() -> FrameworkLabels:
    """
    The framework labels this repository declares.
    """
    return FrameworkLabels.from_toml(
        text=(REPOSITORY_ROOT / RepositoryFile.FRAMEWORK_LABELS).read_text()
    )


# %% ranking


def test_most_changed_frameworks_are_labelled_first(framework_labels):
    changed_files = [
        ChangedFile(path="planner/a.py", changed_line_count=5),
        ChangedFile(path="world/b.py", changed_line_count=3),
        ChangedFile(path="test/world_test/c.py", changed_line_count=4),
        ChangedFile(path="docs/physics.md", changed_line_count=1),
    ]
    assert framework_labels.most_relevant_labels(changed_files=changed_files) == [
        "World",
        "Planner",
    ]


def test_unchanged_frameworks_get_no_label(framework_labels):
    changed_files = [ChangedFile(path="README.md", changed_line_count=10)]
    assert framework_labels.most_relevant_labels(changed_files=changed_files) == []


def test_file_without_changed_lines_still_counts(framework_labels):
    changed_files = [ChangedFile(path="world/image.png", changed_line_count=0)]
    assert framework_labels.most_relevant_labels(changed_files=changed_files) == [
        "World"
    ]


def test_earlier_framework_wins_a_tie(framework_labels):
    changed_files = [
        ChangedFile(path="world/b.py", changed_line_count=2),
        ChangedFile(path="planner/a.py", changed_line_count=2),
        ChangedFile(path="engine/physics.py", changed_line_count=2),
    ]
    assert framework_labels.most_relevant_labels(changed_files=changed_files) == [
        "Planner",
        "World",
    ]


# %% nested packages


def test_file_counts_only_for_the_most_specific_package(framework_labels):
    changed_files = [
        ChangedFile(path="world/kinematics/chain.py", changed_line_count=5),
        ChangedFile(path="planner/a.py", changed_line_count=1),
    ]
    assert framework_labels.most_relevant_labels(changed_files=changed_files) == [
        "Kinematics",
        "Planner",
    ]


def test_file_counts_for_its_package_and_its_topic(framework_labels):
    changed_files = [ChangedFile(path="world/physics.py", changed_line_count=1)]
    assert framework_labels.most_relevant_labels(changed_files=changed_files) == [
        "World",
        "Physics",
    ]


def test_probabilistic_models_are_not_labelled_krrood(repository_framework_labels):
    changed_files = [
        ChangedFile(
            path="krrood/krrood-probabilistic-models/src/model.py",
            changed_line_count=1,
        )
    ]
    assert repository_framework_labels.most_relevant_labels(
        changed_files=changed_files
    ) == ["Probabilistic_model"]


# %% label changes


def test_label_change_replaces_only_framework_labels(framework_labels):
    changed_files = [ChangedFile(path="planner/a.py", changed_line_count=1)]
    label_change = framework_labels.label_change(
        current_labels={"World", "help wanted"}, changed_files=changed_files
    )
    assert label_change == LabelChange(
        added_labels={"Planner"}, removed_labels={"World"}
    )


def test_label_change_is_empty_when_labels_are_current(framework_labels):
    changed_files = [ChangedFile(path="planner/a.py", changed_line_count=1)]
    label_change = framework_labels.label_change(
        current_labels={"Planner"}, changed_files=changed_files
    )
    assert label_change.is_empty


# %% repository configuration


def test_repository_labels_are_unique(repository_framework_labels):
    assert len(repository_framework_labels.labels) == len(
        repository_framework_labels.frameworks
    )


def test_every_repository_path_pattern_matches_a_tracked_file(
    repository_framework_labels,
):
    tracked_paths = subprocess.run(
        ["git", "ls-files"],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPOSITORY_ROOT,
    ).stdout.splitlines()
    unmatched_patterns = [
        pattern
        for framework in repository_framework_labels.frameworks
        for pattern in framework.path_patterns
        if not any(fnmatchcase(path, pattern) for path in tracked_paths)
    ]
    assert unmatched_patterns == []


# %% pull requests


def test_changed_files_are_read_from_the_api(monkeypatch):
    output = (
        f'{{"{ChangedFileKey.PATH}": "world/b.py", '
        f'"{ChangedFileKey.CHANGED_LINE_COUNT}": 7, "status": "modified"}}\n'
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda arguments, **keywords: subprocess.CompletedProcess(
            args=arguments, returncode=0, stdout=output
        ),
    )
    pull_request = PullRequest(repository="owner/name", number=1)
    assert pull_request.changed_files() == [
        ChangedFile(path="world/b.py", changed_line_count=7)
    ]


def test_empty_label_change_runs_no_command(monkeypatch):
    commands = []
    monkeypatch.setattr(
        subprocess, "run", lambda arguments, **keywords: commands.append(arguments)
    )
    PullRequest(repository="owner/name", number=1).apply(
        label_change=LabelChange(added_labels=set(), removed_labels=set())
    )
    assert commands == []
