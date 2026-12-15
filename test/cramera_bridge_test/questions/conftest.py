"""Shared fixtures of the question engine's tests: the recorded scenes of the
dataset."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from cramera_bridge.questions.recorded.bundle_files import DirectoryBundleFiles

from .dataset.files import SCENES


@pytest.fixture
def scenes(tmp_path: Path) -> Path:
    """
    :return: A copy of the dataset's scenes that tests may change.
    """
    copy = tmp_path / "scenes"
    shutil.copytree(SCENES, copy)
    return copy


@pytest.fixture
def files(scenes: Path) -> DirectoryBundleFiles:
    """
    :return: The bundles of the dataset's scenes.
    """
    return DirectoryBundleFiles(root=scenes)
