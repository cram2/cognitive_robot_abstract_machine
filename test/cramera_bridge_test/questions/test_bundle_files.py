"""The directory of bundles the engine reads its scenes from."""

from __future__ import annotations

from http import HTTPStatus

import pytest

from cramera_bridge.questions.exceptions import (
    BundleFileMissing,
    BundleFileOutsideBundle,
    UnknownBundle,
)
from cramera_bridge.questions.recorded.documents import BundleFileName

from .dataset.files import SCENES

BUNDLE = "annotated_run"
"""A bundle of the dataset."""

# %% finding files


def test_a_file_of_a_bundle_is_found_in_its_directory(files, scenes):
    found = files.file(bundle=BUNDLE, relative=BundleFileName.SCENE)
    assert found == (scenes / BUNDLE / BundleFileName.SCENE).resolve()


def test_the_bundles_are_listed_in_name_order(files):
    expected = sorted(
        child.name
        for child in SCENES.iterdir()
        if (child / BundleFileName.SCENE).is_file()
    )
    assert files.bundle_names() == expected
    assert BUNDLE in files.bundle_names()


# %% what is refused


def test_a_bundle_the_directory_does_not_hold_is_unknown(files):
    with pytest.raises(UnknownBundle) as refused:
        files.file(bundle="nowhere", relative=BundleFileName.SCENE)
    assert refused.value.name == "nowhere"
    assert refused.value.status() is HTTPStatus.NOT_FOUND


def test_a_directory_without_a_scene_description_is_no_bundle(files, scenes):
    (scenes / "empty").mkdir()
    with pytest.raises(UnknownBundle):
        files.file(bundle="empty", relative=BundleFileName.SCENE)
    assert "empty" not in files.bundle_names()


def test_a_path_leading_out_of_the_bundle_is_refused(files, scenes):
    neighbour = next(name for name in files.bundle_names() if name != BUNDLE)
    with pytest.raises(BundleFileOutsideBundle) as refused:
        files.file(bundle=BUNDLE, relative=f"../{neighbour}/{BundleFileName.SCENE}")
    assert refused.value.status() is HTTPStatus.BAD_REQUEST


def test_a_bundle_name_leading_out_of_the_directory_is_unknown(files, scenes):
    outside = scenes.parent / "outside"
    outside.mkdir()
    (outside / BundleFileName.SCENE).write_text("{}", encoding="utf-8")
    with pytest.raises(UnknownBundle):
        files.file(bundle="../outside", relative=BundleFileName.SCENE)


def test_a_file_the_bundle_does_not_hold_is_missing(files):
    with pytest.raises(BundleFileMissing) as refused:
        files.file(bundle=BUNDLE, relative="no_such_file.json")
    assert refused.value.relative == "no_such_file.json"
    assert refused.value.status() is HTTPStatus.NOT_FOUND
