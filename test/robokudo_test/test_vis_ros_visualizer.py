"""
Tests of publishing the annotator outputs of a pipeline as ROS images.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from py_trees.blackboard import Blackboard
from rclpy.publisher import Publisher
from rclpy.time import Time
from robokudo.annotators.outputs import AnnotatorOutputPerPipelineMap, AnnotatorOutputs
from robokudo.annotators.testing import EmptyAnnotator
from robokudo.pipeline import Pipeline
from robokudo.vis.ros_visualizer import AllAnnotatorROSVisualizer, SharedROSVisualizer
from robokudo.vis.visualizer import Visualizer
from sensor_msgs.msg import Image

# %% published images


@pytest.fixture
def pipeline() -> Pipeline:
    """
    A pipeline of one annotator whose output is ready to be visualized.
    """
    pipeline = Pipeline("TestPipeline")
    annotator = EmptyAnnotator()
    pipeline.add_child(annotator)
    outputs = AnnotatorOutputs()
    outputs.init_annotator(annotator_name=annotator.name)
    visualized = AnnotatorOutputPerPipelineMap()
    visualized.map[pipeline.name] = outputs
    Blackboard().set("annotator_output_pipeline_map_visualized", visualized)
    return pipeline


@pytest.fixture(params=[SharedROSVisualizer, AllAnnotatorROSVisualizer])
def visualizer(
    request: pytest.FixtureRequest, pipeline: Pipeline
) -> Iterator[Visualizer]:
    """
    Each ROS visualizer of the pipeline, its node destroyed afterwards.
    """
    visualizer = request.param(
        pipeline=pipeline, shared_visualizer_state=Visualizer.SharedState()
    )
    yield visualizer
    visualizer.destroy_node()


@pytest.fixture
def published_images(monkeypatch: pytest.MonkeyPatch) -> list[Image]:
    """
    The images the ROS visualizers publish, recorded instead of sent.
    """
    published = []
    monkeypatch.setattr(
        Publisher, "publish", lambda publisher, message: published.append(message)
    )
    return published


def test_a_tick_publishes_the_annotator_image_labelled_in_opencv_color_order(
    visualizer: Visualizer, published_images: list[Image]
) -> None:
    visualizer.tick()

    (image,) = published_images
    assert image.encoding == "bgr8"


def test_a_published_image_is_stamped_with_the_time_of_the_analysis_it_shows(
    visualizer: Visualizer, pipeline: Pipeline, published_images: list[Image]
) -> None:
    visualizer.tick()

    (image,) = published_images
    assert Time.from_msg(image.header.stamp).nanoseconds == pipeline.get_cas().timestamp
