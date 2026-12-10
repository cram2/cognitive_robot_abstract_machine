"""
Single-reader acquisition and CAS lifecycle.
"""

from __future__ import annotations

# %% Imports
import logging
from dataclasses import dataclass, replace
from functools import partial
from inspect import Parameter, signature
from unittest.mock import Mock

import numpy as np
import pytest
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from py_trees.common import Status
from robokudo.annotators.collection_reader import (
    CollectionReaderAnnotator,
    CollectionReaderParameters,
)
from robokudo.annotators.exceptions import InvalidCollectionReaderParent
from robokudo.cas import CAS, CASViews
from robokudo.descriptors.camera_configs.base_camera_config import BaseCameraConfig
from robokudo.descriptors.camera_configs.config_filereader_playback import (
    FileReaderCameraConfig,
)
from robokudo.exceptions import UnknownWorldFrameError
from robokudo.io.camera_interface import CameraInterface
from robokudo.pipeline import Pipeline
from robokudo.types.core import Query
from semantic_digital_twin.datastructures.camera_model import (
    CameraModality,
    PinholeCameraModel,
)
from semantic_digital_twin.datastructures.camera_resolution import CameraResolution
from semantic_digital_twin.datastructures.field_of_view import FieldOfView
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from ._perception_world import FrameName
from ._perception_world import camera_pose as camera_pose
from .dataset.generic_annotators import DeclarativeCollectionReader


# %% Acquisition fixture
@dataclass(kw_only=True)
class ReaderPipeline:
    """
    A pipeline with a controlled source of sensor data.
    """

    reader: CollectionReaderAnnotator
    """
    Annotator receiving the controlled camera data.
    """

    pipeline: Pipeline
    """
    Pipeline owning the CAS.
    """

    camera_interface: Mock
    """
    Camera interface with controlled readiness and acquisition.
    """


@pytest.fixture
def reader_pipeline() -> ReaderPipeline:
    """
    Construct a single-reader pipeline without external camera services.
    """
    camera_interface = Mock(spec=CameraInterface)
    camera_interface.read_new_frame.side_effect = partial(
        CameraInterface.read_new_frame, camera_interface
    )
    descriptor = CollectionReaderAnnotator.descriptor_type(
        parameters=CollectionReaderParameters.from_defaults(
            camera_configuration=BaseCameraConfig(interface_type="test"),
            camera_interface_type=CameraInterface,
        ),
    )
    reader = CollectionReaderAnnotator(
        descriptor=descriptor, camera_interface=camera_interface
    )
    pipeline = Pipeline(children=[reader])
    return ReaderPipeline(
        reader=reader, pipeline=pipeline, camera_interface=camera_interface
    )


# %% Single-reader configuration


def test_collection_reader_requires_a_descriptor_argument() -> None:
    """
    Camera selection remains mandatory in the generated constructor signature.
    """
    assert (
        signature(CollectionReaderAnnotator).parameters["descriptor"].default
        is Parameter.empty
    )


def test_declarative_reader_initializes_acquisition_state(
    reader_pipeline: ReaderPipeline,
) -> None:
    """
    A reader with a generated constructor obtains the shared runtime defaults.
    """
    reader = DeclarativeCollectionReader(
        descriptor=reader_pipeline.reader.descriptor,
        camera_interface=reader_pipeline.camera_interface,
    )

    assert reader.start_timer is None
    assert reader.iterations_since_last_data == 0
    assert (
        reader.iterations_since_last_data_warning_threshold
        == reader_pipeline.reader.iterations_since_last_data_warning_threshold
    )


def test_collection_reader_uses_configured_camera_interface(
    reader_pipeline: ReaderPipeline,
) -> None:
    """
    The reader retains the explicitly supplied acquisition implementation.
    """
    assert reader_pipeline.reader.camera_interface is reader_pipeline.camera_interface


def test_collection_reader_defaults_to_its_qualified_class_name(
    reader_pipeline: ReaderPipeline,
) -> None:
    """
    The generated constructor uses the shared annotator naming rule.
    """
    reader = reader_pipeline.reader

    assert reader.name == type(reader).__qualname__
    assert reader.qualified_name == f"{type(reader).__qualname__}/{reader.name}"


@pytest.mark.parametrize("configured_name", ["CameraForAE", ""])
def test_collection_reader_preserves_explicit_name(
    reader_pipeline: ReaderPipeline,
    configured_name: str,
) -> None:
    """
    Explicit reader labels survive initialization and dataclass copying.
    """
    original = reader_pipeline.reader
    reader = CollectionReaderAnnotator(
        descriptor=original.descriptor,
        name=configured_name,
        camera_interface=original.camera_interface,
    )
    copied = replace(reader)

    assert reader.name == configured_name
    assert reader.qualified_name == f"{type(reader).__qualname__}/{configured_name}"
    assert copied.name == configured_name
    assert copied.camera_interface is reader.camera_interface
    assert copied.id != reader.id


# %% Acquisition lifecycle


def test_collection_reader_waits_after_dropped_frame(
    reader_pipeline: ReaderPipeline,
) -> None:
    """
    A rejected acquisition cannot advance downstream annotators.
    """
    reader_pipeline.camera_interface.has_new_data.return_value = True
    reader_pipeline.camera_interface.set_data.return_value = False
    original_cas = reader_pipeline.pipeline.cas
    assert reader_pipeline.reader.update() == Status.RUNNING
    assert reader_pipeline.pipeline.cas is original_cas


def test_collection_reader_preserves_timers_after_dropped_frame(
    reader_pipeline: ReaderPipeline,
) -> None:
    """
    A dropped acquisition preserves processing and acquisition wait timers.
    """
    reader_pipeline.camera_interface.has_new_data.return_value = True
    reader_pipeline.camera_interface.set_data.return_value = False
    original_timer = reader_pipeline.pipeline.processing_start_time
    reader_pipeline.reader.start_timer = original_timer

    assert reader_pipeline.reader.update() == Status.RUNNING

    assert reader_pipeline.pipeline.processing_start_time == original_timer
    assert reader_pipeline.reader.start_timer == original_timer


@pytest.mark.parametrize("delivery_result", [None, True])
def test_collection_reader_commits_only_successful_acquisition(
    reader_pipeline: ReaderPipeline, delivery_result: bool | None
) -> None:
    """
    Retrying a dropped frame publishes only the accepted CAS with the next identifier.
    """
    reader_pipeline.camera_interface.has_new_data.return_value = True
    reader_pipeline.camera_interface.set_data.side_effect = [False, delivery_result]
    original_cas = reader_pipeline.pipeline.cas

    assert reader_pipeline.reader.update() == Status.RUNNING
    assert reader_pipeline.reader.update() == Status.SUCCESS

    dropped_cas = reader_pipeline.camera_interface.set_data.call_args_list[0].kwargs[
        "cas"
    ]
    accepted_cas = reader_pipeline.camera_interface.set_data.call_args_list[1].kwargs[
        "cas"
    ]
    assert dropped_cas is not original_cas
    assert accepted_cas is not dropped_cas
    assert reader_pipeline.pipeline.cas is accepted_cas
    assert accepted_cas.cas_id == original_cas.cas_id + 1
    assert reader_pipeline.reader.start_timer is None


def test_collection_reader_waits_without_replacing_cas(
    reader_pipeline: ReaderPipeline,
) -> None:
    """
    Waiting for sensor data preserves the existing CAS.
    """
    reader_pipeline.camera_interface.has_new_data.return_value = False
    original_cas = reader_pipeline.pipeline.cas
    assert reader_pipeline.reader.update() == Status.RUNNING
    assert reader_pipeline.pipeline.cas is original_cas
    reader_pipeline.camera_interface.has_new_data.assert_called_once_with()
    reader_pipeline.camera_interface.set_data.assert_not_called()


def test_collection_reader_populates_fresh_cas(reader_pipeline: ReaderPipeline) -> None:
    """
    Available sensor data is written once to a new pipeline CAS.
    """
    reader_pipeline.camera_interface.has_new_data.return_value = True
    original_cas = reader_pipeline.pipeline.cas
    assert reader_pipeline.reader.update() == Status.SUCCESS
    assert reader_pipeline.pipeline.cas.cas_id == original_cas.cas_id + 1
    reader_pipeline.camera_interface.has_new_data.assert_called_once_with()
    reader_pipeline.camera_interface.set_data.assert_called_once_with(
        cas=reader_pipeline.pipeline.cas, world=reader_pipeline.pipeline.world
    )


def test_collection_reader_preserves_query(reader_pipeline: ReaderPipeline) -> None:
    """
    A fresh sensor CAS retains the existing query object.
    """
    reader_pipeline.camera_interface.has_new_data.return_value = True
    query = Query()
    reader_pipeline.pipeline.cas.query = query
    assert reader_pipeline.reader.update() == Status.SUCCESS
    assert reader_pipeline.pipeline.cas.query is query


def test_collection_reader_reports_wait_threshold(
    reader_pipeline: ReaderPipeline,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Reaching the wait threshold emits a warning and resets the counter.
    """
    reader_pipeline.camera_interface.has_new_data.return_value = False
    reader_pipeline.reader.iterations_since_last_data_warning_threshold = 1
    with caplog.at_level(logging.WARNING):
        assert reader_pipeline.reader.update() == Status.RUNNING
    assert reader_pipeline.reader.iterations_since_last_data == 0
    assert [record.levelno for record in caplog.records] == [
        logging.WARNING,
        logging.WARNING,
    ]


def test_collection_reader_does_not_count_a_rejected_frame_as_missing_data(
    reader_pipeline: ReaderPipeline,
) -> None:
    """
    A frame the camera rejected arrived, so it does not bring the warning about missing
    sensor data closer.
    """
    reader_pipeline.camera_interface.has_new_data.return_value = True
    reader_pipeline.camera_interface.set_data.return_value = False

    assert reader_pipeline.reader.update() == Status.RUNNING

    assert reader_pipeline.reader.iterations_since_last_data == 0


def test_collection_reader_requires_pipeline(reader_pipeline: ReaderPipeline) -> None:
    """
    Acquisition without an owning pipeline fails without asking the camera for data.
    """
    reader_pipeline.camera_interface.has_new_data.return_value = True
    reader_pipeline.pipeline.remove_child(reader_pipeline.reader)
    assert reader_pipeline.reader.update() == Status.FAILURE
    reader_pipeline.camera_interface.read_new_frame.assert_not_called()


def test_collection_reader_keeps_the_query_of_its_acquisition(
    reader_pipeline: ReaderPipeline,
) -> None:
    """
    A query the acquisition brought, such as a replayed one, wins over the current one.
    """
    acquired_query = Query()
    reader_pipeline.camera_interface.has_new_data.return_value = True
    reader_pipeline.camera_interface.set_data.side_effect = lambda cas, world: (
        cas.set_ref(view_name=CASViews.QUERY, value=acquired_query)
    )
    reader_pipeline.pipeline.cas.query = Query()
    assert reader_pipeline.reader.update() == Status.SUCCESS
    assert reader_pipeline.pipeline.cas.query is acquired_query


# %% Behavior-tree initialization


def test_collection_reader_tick_waits_for_data(reader_pipeline: ReaderPipeline) -> None:
    """
    Ticking the reader initializes its behavior-tree state and waits.
    """
    reader_pipeline.camera_interface.has_new_data.return_value = False
    reader_pipeline.reader.feedback_message = "previous feedback"
    reader_pipeline.reader.tick_once()
    assert reader_pipeline.reader.status == Status.RUNNING
    reader_pipeline.camera_interface.set_data.assert_not_called()


def test_collection_reader_initialization_requires_sequence(
    reader_pipeline: ReaderPipeline,
) -> None:
    """
    Invalid parent placement raises the specific initialization error.
    """
    reader_pipeline.pipeline.remove_child(reader_pipeline.reader)
    with pytest.raises(InvalidCollectionReaderParent):
        reader_pipeline.reader.initialise()


# %% camera pose of a frame


class PlacesItsFixedCamera(CameraInterface):
    """
    A camera interface whose every frame was recorded from the camera pose its
    configuration fixes.
    """

    def has_new_data(self) -> bool:
        return True

    def set_data(self, *, cas: CAS, world: World) -> None:
        self.store_camera_observation(
            cas=cas,
            world=world,
            camera_model=PinholeCameraModel.from_field_of_view(
                resolution=CameraResolution(), field_of_view=FieldOfView()
            ),
            camera_frame=FrameName.CAMERA,
            timestamp_nanoseconds=0,
            modalities=(CameraModality.COLOR,),
            world_T_camera=self.static_world_T_camera_if_configured(
                world=world, camera_frame=FrameName.CAMERA
            ),
        )


def fixed_camera_at(
    world_T_camera: HomogeneousTransformationMatrix3Dimensional,
) -> CameraInterface:
    """
    :param world_T_camera: The pose of the camera in the world frame.
    :return: A camera interface whose configuration fixes its camera at
        ``world_T_camera`` against the test frames.
    """
    return PlacesItsFixedCamera(
        camera_configuration=FileReaderCameraConfig(
            static_camera_transform_enabled=True,
            static_world_frame=FrameName.WORLD,
            static_world_T_camera=world_T_camera,
        )
    )


def pipeline_reading(camera_interface: CameraInterface) -> Pipeline:
    """
    :param camera_interface: The camera interface to read from.
    :return: A pipeline whose only annotator reads from ``camera_interface``.
    """
    pipeline = Pipeline("Pipeline")
    pipeline.add_child(
        CollectionReaderAnnotator(
            descriptor=CollectionReaderAnnotator.descriptor_type(
                parameters=CollectionReaderParameters.from_defaults(
                    camera_configuration=camera_interface.camera_configuration,
                    camera_interface_type=type(camera_interface),
                ),
            ),
            camera_interface=camera_interface,
        )
    )
    return pipeline


class TestCameraPoseOfAFrame:
    """
    Where the collection reader places the camera of the frame it reads.
    """

    def test_camera_is_placed_in_the_world_of_the_pipeline(self) -> None:
        camera_interface = fixed_camera_at(camera_pose(x=1.0))
        pipeline = pipeline_reading(camera_interface)
        [reader] = pipeline.children

        reader.update()

        world_T_camera = pipeline.cas.camera_observation.world_T_camera
        assert world_T_camera.child_frame is pipeline.world.get_body_by_name(
            name=FrameName.CAMERA
        )
        assert np.allclose(
            world_T_camera.to_np(),
            camera_interface.camera_configuration.static_world_T_camera.to_np(),
        )

    def test_camera_measured_against_a_frame_the_world_lacks_is_not_placed(
        self,
    ) -> None:
        world = World()
        with world.modify_world():
            world.add_body(body=Body(name=PrefixedName(name="root_of_another_world")))
        pipeline = pipeline_reading(fixed_camera_at(camera_pose()))
        pipeline.world = world
        [reader] = pipeline.children

        with pytest.raises(UnknownWorldFrameError):
            reader.update()


class TestCameraWithoutAFixedPose:
    """
    A camera whose configuration fixes no pose.
    """

    def test_camera_whose_configuration_fixes_no_pose_has_no_pose(self) -> None:
        camera_interface = PlacesItsFixedCamera(
            camera_configuration=FileReaderCameraConfig()
        )
        cas = CAS()

        camera_interface.set_data(cas=cas, world=World())

        assert cas.camera_observation.world_T_camera is None
