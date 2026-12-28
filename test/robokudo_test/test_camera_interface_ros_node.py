"""
Tests that a ROS camera interface uses the ROS node registered for its process.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pytest
from rclpy.exceptions import InvalidTopicNameException
from rclpy.node import Node
from robokudo.descriptors.camera_configs.config_hsr_handcam import HsrHandCameraConfig
from robokudo.descriptors.camera_configs.config_kinect_robot import KinectCameraConfig
from robokudo.descriptors.camera_configs.config_stereo import StereoCameraConfig
from robokudo.io.rectified_depth_camera_interface import RectifiedDepthCameraInterface
from robokudo.io.ros_camera_without_depth_interface import (
    ROSCameraWithoutDepthInterface,
)
from robokudo.descriptors.camera_configs.components import TfComponent
from robokudo.io import camera_interface
from semantic_digital_twin.adapters.ros.node_registry import ROSNodeRegistry
from semantic_digital_twin.exceptions import ROSNodeNotRegisteredError

# %% ROS node ownership


@dataclass(kw_only=True)
class CameraConfigWithoutTF(TfComponent):
    """
    Minimal camera config that does not request TF lookup.
    """

    tf_from: str = "camera_optical_frame"
    """
    Optical frame of the camera.
    """

    lookup_viewpoint: bool = False
    """
    Whether to look the camera pose up through TF.
    """

    interface_type: str = "ROSCameraInterface"
    """
    Selects the ROS camera interface implementation.
    """


@dataclass(kw_only=True)
class RegisteredNode:
    """
    Mimic a registered ROS node.
    """


@pytest.fixture
def node_registry() -> Iterator[ROSNodeRegistry]:
    """
    Provide the empty process registry required by the camera integration tests.
    """
    registry = ROSNodeRegistry()
    registry.clear()
    yield registry
    registry.clear()


def test_ros_camera_interface_uses_registered_node(
    node_registry: ROSNodeRegistry,
) -> None:
    registered_node = RegisteredNode()
    node_registry.register(node=registered_node)

    interface = camera_interface.ROSCameraInterface(CameraConfigWithoutTF())

    assert interface.node is registered_node


def test_ros_camera_interface_raises_when_no_node_is_registered(
    node_registry: ROSNodeRegistry,
) -> None:
    with pytest.raises(ROSNodeNotRegisteredError):
        camera_interface.ROSCameraInterface(CameraConfigWithoutTF())


# %% Camera subscription ownership


@pytest.mark.parametrize(
    ("interface_type", "configuration"),
    [
        (
            camera_interface.KinectCameraInterface,
            KinectCameraConfig(lookup_viewpoint=True),
        ),
        (ROSCameraWithoutDepthInterface, HsrHandCameraConfig()),
        (RectifiedDepthCameraInterface, StereoCameraConfig()),
        (RectifiedDepthCameraInterface, StereoCameraConfig(calibration_tolerance=0)),
    ],
)
def test_close_releases_camera_and_tf_subscriptions(
    *,
    node: Node,
    interface_type: type[camera_interface.ROSCameraInterface],
    configuration: TfComponent,
) -> None:
    """
    Closing a synchronized camera leaves the borrowed node's original subscriptions intact.
    """
    original_subscriptions = tuple(node.subscriptions)
    camera = interface_type(camera_configuration=configuration)
    camera.close()
    assert tuple(node.subscriptions) == original_subscriptions


@pytest.mark.parametrize(
    ("interface_type", "configuration_type"),
    [
        (camera_interface.KinectCameraInterface, KinectCameraConfig),
        (ROSCameraWithoutDepthInterface, HsrHandCameraConfig),
        (RectifiedDepthCameraInterface, StereoCameraConfig),
    ],
)
def test_failed_camera_startup_releases_tf_subscriptions(
    *,
    node: Node,
    interface_type: type[camera_interface.ROSCameraInterface],
    configuration_type: type[
        KinectCameraConfig | HsrHandCameraConfig | StereoCameraConfig
    ],
) -> None:
    """
    A rejected calibration topic releases TF and all image subscriptions opened so far.
    """
    original_subscriptions = tuple(node.subscriptions)
    configuration = configuration_type(
        lookup_viewpoint=True, topic_camera_info="invalid topic"
    )
    with pytest.raises(InvalidTopicNameException):
        interface_type(camera_configuration=configuration)
    assert tuple(node.subscriptions) == original_subscriptions
