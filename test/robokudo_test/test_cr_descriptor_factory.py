"""
Verify camera reader descriptors select registered interfaces and configurations.
"""

from __future__ import annotations

# %% Imports
from unittest.mock import Mock

import cv2
import pytest
from robokudo.annotators.collection_reader import CollectionReaderAnnotator
from robokudo.annotators.core import BaseAnnotator
from robokudo.datastructures.annotator_parameters import AnnotatorPredefinedParameters
from robokudo.descriptors.analysis_engines.demo_usb_camera import AnalysisEngine
from robokudo.descriptors.camera_configs.config_cv_camera_without_depth import (
    OpenCVCameraConfig,
)
from robokudo.descriptors.camera_configs.config_mongodb_playback import (
    MongoCameraConfig,
)
from robokudo.descriptors.factories.cr_descriptor_factory import (
    CollectionReaderDescriptorFactory,
)
from robokudo.io.storage_reader_interface import StorageReaderInterface
from robokudo.pipeline import Pipeline


class TestCrDescriptorFactory(object):
    """
    Check camera selection and configuration validation during reader construction.
    """

    def test_cr_descriptor_factory_valid_interface_name(self) -> None:
        """
        Test the creation of a valid cr descriptor config.
        """
        descriptor = CollectionReaderDescriptorFactory.create_descriptor(camera="mongo")

        assert type(descriptor.parameters.camera_configuration) == MongoCameraConfig
        assert descriptor.parameters.camera_interface_type is StorageReaderInterface

    def test_cr_descriptor_factory_invalid_interface_name(self) -> None:
        """
        Test handling of an invalid cr descriptor config.
        """
        with pytest.raises(ValueError):
            CollectionReaderDescriptorFactory.create_descriptor(
                camera="invalid_interface_name"
            )

    def test_cr_descriptor_factory_valid_additional_config(self) -> None:
        """
        Test passing of valid additional config parameters to the camera config through
        descriptor factory.
        """
        loop = False
        database_name = "other_db_name"

        descriptor = CollectionReaderDescriptorFactory.create_descriptor(
            camera="mongo",
            loop=loop,
            database_name=database_name,
        )

        assert type(descriptor.parameters.camera_configuration) == MongoCameraConfig
        assert descriptor.parameters.camera_interface_type is StorageReaderInterface

        assert descriptor.parameters.camera_configuration.loop == loop
        assert descriptor.parameters.camera_configuration.database_name == database_name

    def test_cr_descriptor_factory_invalid_additional_config(self) -> None:
        """
        Test handling of invalid additional config parameters to the camera config
        through descriptor factory.
        """
        with pytest.raises(TypeError):
            CollectionReaderDescriptorFactory.create_descriptor(
                camera="mongo", invalid_config_key="any_value"
            )


# %% USB camera demo


@pytest.fixture
def usb_camera_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> Pipeline:
    """
    Build the real demo without camera hardware and restore application defaults.
    """
    monkeypatch.setattr(AnnotatorPredefinedParameters(), "global_with_depth", True)
    capture = Mock(spec=cv2.VideoCapture)
    capture.isOpened.return_value = True
    capture.get.return_value = -1.0
    monkeypatch.setattr(cv2, "VideoCapture", Mock(return_value=capture))
    return AnalysisEngine().implementation()


def test_usb_camera_demo_builds_with_real_opencv_configuration(
    usb_camera_pipeline: Pipeline,
) -> None:
    """
    The demo creates its camera reader using the registered OpenCV configuration.
    """
    reader = next(
        child
        for child in usb_camera_pipeline.children
        if isinstance(child, CollectionReaderAnnotator)
    )
    assert type(reader.descriptor.parameters.camera_configuration) is OpenCVCameraConfig


def test_usb_camera_demo_disables_depth_before_constructing_annotators(
    usb_camera_pipeline: Pipeline,
) -> None:
    """
    Every annotator snapshots color-only settings when the depthless demo is built.
    """
    annotators = [
        child
        for child in usb_camera_pipeline.children
        if isinstance(child, BaseAnnotator)
    ]
    assert annotators
    for annotator in annotators:
        assert annotator.descriptor.parameters.global_with_depth is False
    assert AnnotatorPredefinedParameters().global_with_depth is False
