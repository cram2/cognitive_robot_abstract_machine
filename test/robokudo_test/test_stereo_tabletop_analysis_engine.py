"""
Tests that the stereo tabletop engine segments what a stereo camera driver publishes.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field

import numpy as np
import pytest
from py_trees.common import Status
from rclpy.node import Node
from rclpy.publisher import Publisher
from robokudo.annotators.collection_reader import CollectionReaderAnnotator
from robokudo.annotators.pointcloud_crop import PointcloudCropAnnotator
from robokudo.cas import CAS, CASViews
from robokudo.datastructures.ros_image_encoding import ROSImageEncoding
from robokudo.descriptors.analysis_engines.stereo_tabletop import AnalysisEngine
from robokudo.descriptors.camera_configs.config_foundation_stereo import (
    FoundationStereoCameraConfig,
)
from robokudo.descriptors.camera_configs.config_ray_tracing import (
    RayTracingCameraConfiguration,
    WorldDescriptorSource,
)
from robokudo.descriptors.camera_configs.config_stereo import StereoCameraConfig
from robokudo.descriptors.camera_configs.config_zed import ZedCameraConfig
from robokudo.io.camera_model_adapters import RosCameraModelAdapter
from robokudo.io.ray_tracing_camera_interface import RayTracingCameraInterface
from robokudo.types.scene import ObjectHypothesis
from robokudo.utils.cv_bridge_workaround import CVBridgeWorkaround
from robokudo.utils.tree_execution import run_tree_once
from semantic_digital_twin.spatial_computations.raytracer import RayTracer
from semantic_digital_twin.world import World
from sensor_msgs.msg import CameraInfo, Image

# %% Stereo camera driver


@dataclass(kw_only=True)
class RenderedStereoDriver:
    """
    Publishes a rendered table with two cylinders the way a stereo camera driver does.
    """

    node: Node
    """
    Node the images are published from.
    """

    camera_configuration: StereoCameraConfig
    """
    Topics and optical frame to publish with.
    """

    color: Image = field(init=False)
    """
    Rendered left image.
    """

    depth: Image = field(init=False)
    """
    Rendered depth in meters, aligned to the left image.
    """

    calibration: CameraInfo = field(init=False)
    """
    Calibration of the rendering camera.
    """

    color_publisher: Publisher = field(init=False)
    """
    Publishes the left image.
    """

    depth_publisher: Publisher = field(init=False)
    """
    Publishes the depth.
    """

    calibration_publisher: Publisher = field(init=False)
    """
    Publishes the calibration.
    """

    def __post_init__(self) -> None:
        """
        Render the scene once and publish it periodically from then on.
        """
        self._render_scene()
        configuration = self.camera_configuration
        self.color_publisher = self.node.create_publisher(
            Image, configuration.topic_color, configuration.history_depth
        )
        self.depth_publisher = self.node.create_publisher(
            Image, configuration.topic_depth, configuration.history_depth
        )
        self.calibration_publisher = self.node.create_publisher(
            CameraInfo, configuration.topic_camera_info, configuration.history_depth
        )
        self.node.create_timer(0.2, self.publish_acquisition)

    def _render_scene(self) -> None:
        """
        Fill the messages with the rendered images and their calibration.
        """
        cas = CAS()
        RayTracingCameraInterface(
            camera_configuration=RayTracingCameraConfiguration(
                source=WorldDescriptorSource(
                    descriptor_name="world_semdt_raytracer_cylinders"
                )
            )
        ).set_data(cas=cas, world=World())
        bridge = CVBridgeWorkaround()
        depth_in_meters = (
            cas.get(view_name=CASViews.DEPTH_IMAGE) / RayTracer.millimeters_per_meter
        ).astype(np.float32)
        self.color = bridge.cv2_to_imgmsg(
            cv_image=cas.get(view_name=CASViews.COLOR_IMAGE),
            encoding=ROSImageEncoding.BGR8,
        )
        self.depth = bridge.cv2_to_imgmsg(
            cv_image=depth_in_meters, encoding=ROSImageEncoding.FLOAT32_SINGLE_CHANNEL
        )
        self.calibration = RosCameraModelAdapter.to_camera_info(
            camera_model=cas.camera_observation.effective_camera_model,
            frame_id=self.camera_configuration.tf_from,
        )

    def publish_acquisition(self) -> None:
        """
        Publish the images and the calibration as one new acquisition.
        """
        stamp = self.node.get_clock().now().to_msg()
        for message in (self.color, self.depth, self.calibration):
            message.header.frame_id = self.camera_configuration.tf_from
            message.header.stamp = stamp
        self.color_publisher.publish(self.color)
        self.depth_publisher.publish(self.depth)
        self.calibration_publisher.publish(self.calibration)


# %% Segmentation


def test_objects_on_the_table_are_segmented(
    node: Node, other_process_node: Node
) -> None:
    """
    Both cylinders on the table become object hypotheses, without a camera pose in TF.
    """
    RenderedStereoDriver(
        node=other_process_node, camera_configuration=ZedCameraConfig()
    )
    pipeline = AnalysisEngine().implementation()

    status = run_tree_once(pipeline, node, max_iterations=200, tick_rate=20)

    assert status is Status.SUCCESS
    hypotheses = pipeline.cas.filter_annotations_by_type(
        type_to_include=ObjectHypothesis
    )
    assert len(hypotheses) == 2


# %% Camera selection


@pytest.mark.parametrize(
    "configuration_type",
    [StereoCameraConfig, FoundationStereoCameraConfig, ZedCameraConfig],
)
def test_engine_reads_from_the_selected_camera(
    node: Node, configuration_type: type[StereoCameraConfig]
) -> None:
    """
    The collection reader uses the stereo preset the engine was given.
    """
    pipeline = AnalysisEngine(
        camera_configuration_type=configuration_type
    ).implementation()

    reader = next(
        child
        for child in pipeline.children
        if isinstance(child, CollectionReaderAnnotator)
    )
    assert type(reader.descriptor.parameters.camera_configuration) is configuration_type


# %% Background


def test_points_beyond_the_maximum_distance_are_cropped(node: Node) -> None:
    """
    The crop ends at the distance the engine was given.
    """
    engine = AnalysisEngine(maximum_distance=0.7)

    crop = next(
        child
        for child in engine.implementation().children
        if isinstance(child, PointcloudCropAnnotator)
    )

    assert crop.descriptor.parameters.maximum_z == engine.maximum_distance
