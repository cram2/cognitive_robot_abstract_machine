"""
Tests that the ROS visualizers publish the images annotators output.
"""

from __future__ import annotations

# %% Imports
from collections.abc import Iterator
from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import pytest
from py_trees.blackboard import Blackboard
from rclpy.node import Node
from robokudo.annotators.outputs import (
    AnnotatorOutputPerPipelineMap,
    AnnotatorOutputs,
)
from robokudo.annotators.testing import SlowAnnotator
from robokudo.pipeline import Pipeline
from robokudo.utils.cv_bridge_workaround import CVBridgeWorkaround
from robokudo.vis.ros_visualizer import AllAnnotatorROSVisualizer, SharedROSVisualizer
from robokudo.vis.visualizer import Visualizer

# %% Annotator output


@pytest.fixture
def annotator() -> SlowAnnotator:
    """
    The annotator whose output is visualized.
    """
    return SlowAnnotator()


@pytest.fixture
def annotator_image() -> npt.NDArray[np.uint8]:
    """
    An image no visualizer draws by itself.
    """
    return np.full((48, 64, 3), 127, dtype=np.uint8)


@pytest.fixture
def visualized_pipeline(
    node: Node, annotator: SlowAnnotator, annotator_image: npt.NDArray[np.uint8]
) -> Pipeline:
    """
    A pipeline whose annotator has output an image.
    """
    pipeline = Pipeline(name="VisualizedPipeline", children=[annotator])
    outputs = AnnotatorOutputs()
    outputs.init_annotator(annotator_name=annotator.name)
    outputs.outputs[annotator.name].set_image(img=annotator_image)
    output_map = AnnotatorOutputPerPipelineMap()
    output_map.map[pipeline.name] = outputs
    Blackboard().set("annotator_output_pipeline_map_visualized", output_map)
    return pipeline


# %% Visualizers


@pytest.fixture
def all_annotator_visualizer(
    visualized_pipeline: Pipeline,
) -> Iterator[AllAnnotatorROSVisualizer]:
    """
    A visualizer publishing the output of every annotator.
    """
    visualizer = AllAnnotatorROSVisualizer(pipeline=visualized_pipeline)
    yield visualizer
    visualizer.destroy_node()


@pytest.fixture
def shared_visualizer(
    visualized_pipeline: Pipeline, annotator: SlowAnnotator
) -> Iterator[SharedROSVisualizer]:
    """
    A visualizer publishing the output of the selected annotator.
    """
    state = Visualizer.SharedState()
    state.active_annotator = annotator
    visualizer = SharedROSVisualizer(
        pipeline=visualized_pipeline, shared_visualizer_state=state
    )
    yield visualizer
    visualizer.destroy_node()


# %% Publishing


def test_image_of_every_annotator_is_published(
    all_annotator_visualizer: AllAnnotatorROSVisualizer,
    annotator: SlowAnnotator,
    annotator_image: npt.NDArray[np.uint8],
) -> None:
    all_annotator_visualizer.update_ros_image_publishers()
    publisher = Mock()
    all_annotator_visualizer.ros_image_publishers[annotator.name] = publisher

    all_annotator_visualizer.tick()

    [message] = publisher.publish.call_args.args
    np.testing.assert_array_equal(
        CVBridgeWorkaround().imgmsg_to_cv2(img_msg=message), annotator_image
    )


def test_image_of_the_selected_annotator_is_published(
    shared_visualizer: SharedROSVisualizer,
    annotator_image: npt.NDArray[np.uint8],
) -> None:
    shared_visualizer.ros_image_publisher = Mock()

    shared_visualizer.tick()

    [message] = shared_visualizer.ros_image_publisher.publish.call_args.args
    assert (message.height, message.width) == annotator_image.shape[:2]
