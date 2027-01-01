"""
Fixtures shared by the development tools tests.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
from basstler.locations import ProjectLocation
from krrood.development_tools.issue_forms.issue_form_files import (
    RepositoryIssueFormsModule,
)
from typing_extensions import Callable, Iterator

from .dataset_files import DatasetFile


@pytest.fixture
def copy_into_temporary_directory(
    tmp_path: Path,
) -> Callable[[DatasetFile, str], Path]:
    """
    :return: A function copying a dataset file or directory into ``tmp_path`` under a
        given name.
    """

    def copy(dataset_file: DatasetFile, file_name: str) -> Path:
        destination = tmp_path / file_name
        if dataset_file.is_dir():
            shutil.copytree(dataset_file, destination)
        else:
            shutil.copyfile(dataset_file, destination)
        return destination

    return copy


@pytest.fixture
def repository_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    :return: An empty directory, made the working directory, standing in for a
        repository root.
    """
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def playbook_repository(
    repository_root: Path,
    copy_into_temporary_directory: Callable[[DatasetFile, str], Path],
) -> Path:
    """
    :return: :func:`repository_root`, holding a playbook that chooses krrood's rules.
    """
    copy_into_temporary_directory(
        DatasetFile.PROJECT_PLAYBOOK, ProjectLocation.PLAYBOOK.name
    )
    return repository_root


@pytest.fixture
def forget_project_issue_forms() -> Iterator[None]:
    """
    Remove the repository's issue forms module from the imported modules after the test,
    so that the next test imports its own.
    """
    yield
    for module_name in list(sys.modules):
        if module_name.split(".")[0] == RepositoryIssueFormsModule.ISSUE_FORMS:
            del sys.modules[module_name]


@pytest.fixture
def project_issue_forms_repository(
    repository_root: Path,
    copy_into_temporary_directory: Callable[[DatasetFile, str], Path],
    forget_project_issue_forms: None,
) -> Path:
    """
    :return: :func:`repository_root`, holding the repository's issue forms module.
    """
    copy_into_temporary_directory(
        DatasetFile.PROJECT_ISSUE_FORMS_MODULE,
        f"{RepositoryIssueFormsModule.ISSUE_FORMS}.py",
    )
    return repository_root
