"""
Compare the native RGB-D demo and legacy demo on one recorded acquisition.
"""

from __future__ import annotations

# %% Imports

from datetime import timedelta
from sys import maxsize
from unittest.mock import Mock

import numpy as np
import pytest
from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue
from py_trees.common import Status
from semantic_digital_twin.semantic_annotations.mixins import IsPerceivable
from typing_extensions import TYPE_CHECKING

from robokudo.cas import CAS, CASViews
from robokudo.descriptors.analysis_engines.demo import AnalysisEngine as LegacyDemo
from robokudo.descriptors.analysis_engines import statechart_rgbd_demo
from robokudo.descriptors.camera_configs.config_filereader_playback import (
    FileReaderCameraConfig,
)
from robokudo.io.file_reader_interface import RGBDFileReaderInterface
from robokudo.statechart.perception_context import (
    PerceptionContext,
    PerceptionVisualizationContext,
)
from robokudo.types.annotation import Plane
from robokudo.types.scene import ObjectHypothesis

from .._perception_world import wait_until, world_with_a_head_camera
from ._annotator_mimics import compile_perception_executor

if TYPE_CHECKING:
    from pathlib import Path
    from collections.abc import Iterator

    from rclpy.node import Node
    from robokudo.statechart.nodes import PerceptionPipeline

    from robokudo.annotators.outputs import AnnotatorOutputPerPipelineMap

# %% Recorded input parity


@pytest.fixture
def context() -> Iterator[StatechartContext]:
    """
    Provide a paced context and release the demo camera after the pass.
    """
    context = StatechartContext(world=world_with_a_head_camera(), tick_duration=1 / 30)
    perception = PerceptionContext()
    context.add_extension(extension=perception)
    try:
        yield context
    finally:
        perception.close_cameras()


def build_recorded_demo(
    *,
    context: StatechartContext,
    configuration: FileReaderCameraConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> PerceptionPipeline:
    """
    Build the normal demo with a recorded acquisition in place of live ROS topics.
    """
    monkeypatch.setattr(
        statechart_rgbd_demo,
        "KinectCameraInterface",
        Mock(return_value=RGBDFileReaderInterface(camera_configuration=configuration)),
    )
    return statechart_rgbd_demo.AnalysisEngine().build(context=context)


@pytest.mark.parametrize(
    ("with_camera_pose", "view_key", "image_view"),
    [(False, "1", CASViews.COLOR_IMAGE), (True, "2", CASViews.DEPTH_IMAGE)],
)
def test_native_rgbd_demo_matches_legacy_demo_on_one_recorded_frame(
    cup_on_counter_directory: Path,
    node: Node,
    context: StatechartContext,
    monkeypatch: pytest.MonkeyPatch,
    annotator_output_buffer: AnnotatorOutputPerPipelineMap,
    with_camera_pose: bool,
    view_key: str,
    image_view: CASViews,
) -> None:
    """
    The same tabletop frame yields matching clouds, clusters, viewer data and beliefs.
    """
    configuration = FileReaderCameraConfig(
        target_directory=str(cup_on_counter_directory),
        static_camera_transform_enabled=with_camera_pose,
    )
    legacy = LegacyDemo().implementation()
    initialization, acquisition, preprocessing, crop, plane, clustering, _ = (
        legacy.children
    )
    legacy.remove_child(initialization)
    legacy.remove_child(acquisition)
    preprocessing.key_callback(key=ord(view_key))
    # Isolate the cup on this particular counter and make plane fitting reproducible.
    crop.descriptor.parameters.minimum_x = -0.3
    crop.descriptor.parameters.maximum_x = 0.3
    plane.descriptor.parameters.random_seed = 31
    legacy.world = world_with_a_head_camera()
    legacy.setup()
    frame = RGBDFileReaderInterface(camera_configuration=configuration).read_new_frame(
        world=legacy.world
    )
    assert isinstance(frame, CAS)
    legacy.create_new_cas(acquired_cas=frame)

    def legacy_finished() -> bool:
        """
        Advance the legacy pipeline until the pass succeeds or fails.
        """
        legacy.tick_once()
        return legacy.status in (Status.SUCCESS, Status.FAILURE)

    assert wait_until(legacy_finished, timeout=timedelta(seconds=15))
    assert legacy.status == Status.SUCCESS

    world = context.world
    pipeline = build_recorded_demo(
        context=context, configuration=configuration, monkeypatch=monkeypatch
    )
    _, native_preprocessing, native_crop, native_plane, _, _ = pipeline.nodes
    native_preprocessing.key_callback(key=ord(view_key))
    native_crop.parameters = crop.descriptor.parameters
    native_plane.parameters = plane.descriptor.parameters
    visualization = PerceptionVisualizationContext()
    executor = compile_perception_executor(
        context=context, pipeline=pipeline, visualization=visualization, once=True
    )
    executor.tick_until_end()
    assert pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
    acquisition_view, crop_view, plane_view, clustering_view = visualization.snapshots[
        0
    ].visualizations
    expected_cloud = frame.get(view_name=CASViews.CLOUD)
    (cropped_cloud,) = crop_view.geometries
    np.testing.assert_array_equal(
        acquisition_view.image, frame.get(view_name=image_view)
    )
    np.testing.assert_allclose(
        np.asarray(cropped_cloud.points), np.asarray(expected_cloud.points)
    )
    np.testing.assert_allclose(
        np.asarray(cropped_cloud.colors), np.asarray(expected_cloud.colors)
    )
    np.testing.assert_array_equal(
        crop_view.image, crop.get_annotator_output_struct().image
    )
    [expected_plane] = frame.filter_annotations_by_type(type_to_include=Plane)
    [detected_plane] = pipeline.cas.filter_annotations_by_type(type_to_include=Plane)
    np.testing.assert_allclose(detected_plane.model, expected_plane.model)
    assert detected_plane.inliers == expected_plane.inliers
    assert [geometry["name"] for geometry in plane_view.geometries] == [
        geometry["name"] for geometry in plane.get_annotator_output_struct().geometries
    ]

    [expected_cluster] = frame.filter_annotations_by_type(
        type_to_include=ObjectHypothesis
    )
    [detected_cluster] = pipeline.cas.filter_annotations_by_type(
        type_to_include=ObjectHypothesis
    )
    assert detected_cluster.source == expected_cluster.source
    np.testing.assert_allclose(
        np.asarray(detected_cluster.points.points),
        np.asarray(expected_cluster.points.points),
    )
    np.testing.assert_array_equal(detected_cluster.roi.mask, expected_cluster.roi.mask)
    np.testing.assert_array_equal(
        clustering_view.image, clustering.get_annotator_output_struct().image
    )

    expected_beliefs = legacy.world.get_semantic_annotations_by_type(
        semantic_annotation_type=IsPerceivable
    )
    beliefs = world.get_semantic_annotations_by_type(
        semantic_annotation_type=IsPerceivable
    )
    assert len(beliefs) == len(expected_beliefs) == int(with_camera_pose)
    for belief, expected_belief in zip(beliefs, expected_beliefs, strict=True):
        assert type(belief) is type(expected_belief)
        np.testing.assert_allclose(
            belief.root.parent_connection.origin.to_np(),
            expected_belief.root.parent_connection.origin.to_np(),
        )


def test_world_update_does_not_run_when_clustering_fails(
    cup_on_counter_directory: Path,
    node: Node,
    context: StatechartContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A frame with too few points above its plane fails before the world update.
    """
    configuration = FileReaderCameraConfig(
        target_directory=str(cup_on_counter_directory),
        static_camera_transform_enabled=True,
    )
    pipeline = build_recorded_demo(
        context=context, configuration=configuration, monkeypatch=monkeypatch
    )
    _, _, _, _, clustering, world_update = pipeline.nodes
    clustering.parameters.minimum_on_plane_point_count = maxsize
    visualization = PerceptionVisualizationContext()
    executor = compile_perception_executor(
        context=context, pipeline=pipeline, visualization=visualization, once=True
    )
    executor.tick_until_end()
    assert pipeline.life_cycle_state == LifeCycleValue.FAILED
    assert clustering.life_cycle_state == LifeCycleValue.FAILED
    assert world_update.life_cycle_state == LifeCycleValue.NOT_STARTED
